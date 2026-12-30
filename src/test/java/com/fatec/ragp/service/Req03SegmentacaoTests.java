package com.fatec.ragp.service;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.Mockito.atLeast;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.List;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.HuggingFaceTokenizer;
import dev.langchain4j.model.output.Response;

/**
 * Objetivo - evitar o vies de automação (ou vies de complacencia) Testar os mecanismos da função SegmentadorDocumento, 
 * garantindo que ele respeite os limites de tokens e overlap entre chunks consecutivos.
 */

class Req03SegmentacaoTests {

    private static final int MAX_TOKENS = 512;
    private static final int OVERLAP_TOKENS = 50;

    private SegmentadorDocumento segmentacao;
    private HuggingFaceTokenizer tokenizer;
    private EmbeddingModel embeddingModel;

    @BeforeEach
    void setUp() {
        embeddingModel = mock(EmbeddingModel.class);
        when(embeddingModel.embedAll(anyList())).thenAnswer(invocation -> {
            List<TextSegment> segmentos = invocation.getArgument(0);
            assertTrue(segmentos.size() <= 8, "O lote de embeddings excedeu 8 unidades");
            return Response.from(segmentos.stream()
                    .map(segment -> {
                        float valor = segment.text().contains("arquitetura") ? 1.0f : 0.5f;
                        return Embedding.from(new float[]{valor, 0.0f});
                    })
                    .toList());
        });
        segmentacao = new SegmentadorDocumento(
                embeddingModel,
                MAX_TOKENS,
                OVERLAP_TOKENS,
                0.75
        );
        tokenizer = new HuggingFaceTokenizer();
    }

   
    @Test
    @DisplayName("Deve respeitar limite de tokens por chunk e limitar overlap entre pares consecutivos")
    void deveValidarLimiteDeTokensEOverlapComEstimador() {
        
        // Usar a mesma implementação de TokenCountEstimator do splitter (neste exemplo HuggingFaceTokenCountEstimator)
        tokenizer = new HuggingFaceTokenizer(); // ou seu bean/estimator injetado

        // Termos distintos evitam que uma substring repetida seja confundida com overlap real.
        StringBuilder texto = new StringBuilder();
        for (int i = 1; i <= 2400; i++) {
            texto.append("termo").append(i).append(" ");
        }
        Document documento = Document.from(texto.toString());

        List<TextSegment> segmentos = segmentacao.extrairSegmentos(documento);
        assertTrue(segmentos.size() >= 2, "Esperava ao menos 2 segmentos para validar overlap");

        for (int i = 0; i < segmentos.size(); i++) {
            int tokens = tokenizer.estimateTokenCountInText(segmentos.get(i).text());
            assertTrue(
                    tokens <= MAX_TOKENS,
                    "Segmento " + i + " excedeu o limite: " + tokens + " > " + MAX_TOKENS
            );
        }

        for (int i = 0; i < segmentos.size() - 1; i++) {
            String atual = segmentos.get(i).text();
            String proximo = segmentos.get(i + 1).text();

            String sobreposicao = extrairSobreposicaoLiteral(atual, proximo);
            int tokensOverlap = sobreposicao.isBlank() ? 0 : tokenizer.estimateTokenCountInText(sobreposicao);

            assertTrue(
                    tokensOverlap > 0,
                    "Não foi encontrada sobreposição entre os segmentos " + i + " e " + (i + 1)
                            + "\nSegmento atual: " + atual
                            + "\nPróximo segmento: " + proximo
            );
            assertTrue(
                    tokensOverlap <= OVERLAP_TOKENS,
                    "Overlap entre " + i + " e " + (i + 1) + " excedeu " + OVERLAP_TOKENS
                            + " tokens (encontrado: " + tokensOverlap + ")"
            );
        }
        verify(embeddingModel, atLeast(2)).embedAll(anyList());
    }

    @Test
    @DisplayName("Deve criar uma fronteira semântica quando embeddings consecutivos forem pouco similares")
    void deveRespeitarMudancaSemantica() {
        EmbeddingModel embeddingModel = mock(EmbeddingModel.class);
        when(embeddingModel.embedAll(anyList())).thenAnswer(invocation -> {
            List<TextSegment> segmentos = invocation.getArgument(0);
            return Response.from(segmentos.stream()
                    .map(segment -> segment.text().contains("Arquitetura")
                            ? Embedding.from(new float[]{1.0f, 0.0f})
                            : Embedding.from(new float[]{-1.0f, 0.0f}))
                    .toList());
        });

        SegmentadorDocumento segmentadorSemantico =
                new SegmentadorDocumento(embeddingModel, MAX_TOKENS, OVERLAP_TOKENS, 0.75);
        Document documento = Document.from(
                "Arquitetura de software define componentes e integracoes. "
                        + "Receita de bolo leva farinha ovos e fermento."
        );

        List<TextSegment> segmentos = segmentadorSemantico.extrairSegmentos(documento);

        assertTrue(
                segmentos.size() >= 2,
                "Esperava segmentação na mudança semântica. Segmentos encontrados: " + segmentos
        );
    }

    @Test
    @DisplayName("Deve informar qual lote falhou quando o servidor de embeddings estiver indisponível")
    void deveInformarLoteComFalhaNoEmbedding() {
        EmbeddingModel embeddingModelIndisponivel = mock(EmbeddingModel.class);
        when(embeddingModelIndisponivel.embedAll(anyList()))
                .thenThrow(new RuntimeException("Ollama indisponível"));
        SegmentadorDocumento segmentadorIndisponivel =
                new SegmentadorDocumento(embeddingModelIndisponivel, MAX_TOKENS, OVERLAP_TOKENS, 0.75);

        IllegalStateException erro = assertThrows(
                IllegalStateException.class,
                () -> segmentadorIndisponivel.extrairSegmentos(
                        Document.from("Uma frase para testar falha no serviço Ollama.")));

        assertTrue(erro.getMessage().contains("unidades 1-1 de 1"));
        assertTrue(erro.getCause().getMessage().contains("Ollama indisponível"));
    }

    private static String extrairSobreposicaoLiteral(String anterior, String proximo) {
        int maxBusca = Math.min(anterior.length(), proximo.length());
        for (int tamanho = maxBusca; tamanho > 0; tamanho--) {
            String sufixo = anterior.substring(anterior.length() - tamanho);
            if (proximo.startsWith(sufixo)) {
                return sufixo;
            }
        }
        return "";
    }
}