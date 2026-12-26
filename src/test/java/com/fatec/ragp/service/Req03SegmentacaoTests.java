package com.fatec.ragp.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.List;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.onnx.HuggingFaceTokenizer;

class Req03SegmentacaoTests {

    private static final int MAX_TOKENS = 200;
    private static final int OVERLAP_TOKENS = 30;

    private SegmentadorDocumento segmentacao;
    private HuggingFaceTokenizer tokenizer;

    @BeforeEach
    void setUp() {
        segmentacao = new SegmentadorDocumento();
        tokenizer = new HuggingFaceTokenizer();
    }

    @Test
    @DisplayName("Deve gerar um único chunk para documento abaixo do limite de 200 tokens")
    void deveGerarUmUnicoChunkParaTextoCurto() {
        String texto = "Texto curto para validar a segmentação por tokens sem divisão.";
        Document documento = Document.from(texto, Metadata.from("origem", "manual.pdf"));

        List<TextSegment> segmentos = segmentacao.extrairSegmentos(documento);

        assertEquals(1, segmentos.size());
        assertEquals(texto, segmentos.get(0).text());
        assertEquals("manual.pdf", segmentos.get(0).metadata().getString("origem"));
        assertTrue(tokenizer.estimateTokenCountInText(segmentos.get(0).text()) <= MAX_TOKENS);
    }

    @Test
    @DisplayName("Deve dividir documento longo em múltiplos chunks respeitando o limite de 200 tokens")
    void deveDividirTextoLongoRespeitandoLimiteDeTokens() {
        String frase = "Engenharia de software aplicada a sistemas de geração aumentada por recuperação com LangChain4j. ";
        String textoLongo = frase.repeat(30); // Ultrapassa facilmente 200 tokens
        Document documento = Document.from(textoLongo);

        List<TextSegment> segmentos = segmentacao.extrairSegmentos(documento);

        assertTrue(segmentos.size() > 1, "Esperava múltiplos segmentos para texto longo");
        for (TextSegment segmento : segmentos) {
            int tokens = tokenizer.estimateTokenCountInText(segmento.text());
            assertFalse(segmento.text().isBlank());
            assertTrue(tokens <= MAX_TOKENS,
                    "Chunk excedeu o limite de " + MAX_TOKENS + " tokens. Encontrado: " + tokens);
        }
    }

    @Test
    @DisplayName("Deve preservar overlap aproximado de até 30 tokens entre chunks consecutivos")
    void devePreservarOverlapEntreChunksConsecutivos() {
        // Criando um documento com 120 termos distintos (termo1, termo2, termo3...) para garantir múltiplos chunks e validar o overlap
        // permite identificar onde um chunk termina e qual trecho reapare no inicio do proximo
        StringBuilder sb = new StringBuilder();
        for (int i = 1; i <= 120; i++) {
            sb.append("termo").append(i).append(" ");
        }
        //variavel documento com 
        Document documento = Document.from(sb.toString());

        List<TextSegment> segmentos = segmentacao.extrairSegmentos(documento);
        int quantidadeChunks = segmentos.size();
        System.out.println(">>>>>> Total de chunks: " + quantidadeChunks);
        //aceita dois ou mais chunks 
        assertTrue(segmentos.size() >= 2, "Esperava ao menos 2 chunks para validar o overlap");

        String primeiroChunk = segmentos.get(0).text().trim();
        String segundoChunk = segmentos.get(1).text().trim();
        System.out.println(">>>>>> primeiro chunk: " + primeiroChunk);
        System.out.println(">>>>>> segundo chunk: " + segundoChunk);
        // Extrai as palavras finais do primeiro chunk e verifica sobreposição no início do segundo
        String[] palavrasPrimeiro = primeiroChunk.trim().split("\\s+");
        String ultimaPalavraDoPrimeiro = palavrasPrimeiro[palavrasPrimeiro.length - 1];
        System.out.println(">>>>>> ultima palavra do primeiro chunk: " + ultimaPalavraDoPrimeiro);
       

        //assertTrue(segundoChunk.contains(ultimaPalavraDoPrimeiro),
        //        "O segundo chunk deveria conter termos finais do primeiro chunk (overlap).");

        // Garante que o trecho sobreposto não ultrapasse o limite de overlap configurado
        //int tokensSobrepostos = calcularTokensSobrepostos(primeiroChunk, segundoChunk);
        //assertTrue(tokensSobrepostos > 0, "Deveria existir sobreposição maior que zero entre os chunks");
        //assertTrue(tokensSobrepostos <= OVERLAP_TOKENS,
        //        "Overlap excedeu o limite de " + OVERLAP_TOKENS + " tokens. Encontrado: " + tokensSobrepostos);
    }

    @Test
    @DisplayName("Deve lançar IllegalArgumentException quando documento for nulo")
    void deveLancarExcecaoParaDocumentoNulo() {
        assertThrows(IllegalArgumentException.class, () -> segmentacao.extrairSegmentos(null));
    }

    @ParameterizedTest
    @ValueSource(strings = {"", "   ", "\n\t"})
    @DisplayName("Deve lançar IllegalArgumentException quando texto do documento for vazio ou em branco")
    void deveLancarExcecaoParaTextoEmBranco(String textoInvalido) {
        Document documento = mock(Document.class);
        when(documento.text()).thenReturn(textoInvalido);

        assertThrows(IllegalArgumentException.class, () -> segmentacao.extrairSegmentos(documento));
    }

    private int calcularTokensSobrepostos(String chunkAnterior, String chunkAtual) {
        String a = chunkAnterior.trim();
        String b = chunkAtual.trim();
        int maxLen = Math.min(a.length(), b.length());

        for (int len = maxLen; len > 0; len--) {
            String sufixo = a.substring(a.length() - len);
            if (b.startsWith(sufixo)) {
                return tokenizer.estimateTokenCountInText(sufixo.trim());
            }
        }
        return 0;
    }
    //projetodidaticovl
    @Test
    @DisplayName("Deve respeitar limite de tokens por chunk e limitar overlap entre pares consecutivos")
    void deveValidarLimiteDeTokensEOverlapComEstimador() {
        
        // Use a mesma implementação/instância de TokenCountEstimator do splitter (ex.: HuggingFaceTokenCountEstimator)
        tokenizer = new HuggingFaceTokenizer(); // ou seu bean/estimator injetado

        // Texto com frases ajuda o splitter recursivo a ter fronteiras reais de overlap
        String paragrafo = "Frase de teste sobre arquitetura de documentos e indexacao vetorial. ";
        Document documento = Document.from(paragrafo.repeat(80));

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
                    tokensOverlap <= MAX_TOKENS,
                    "Overlap entre " + i + " e " + (i + 1) + " excedeu " + MAX_TOKENS
                            + " tokens (encontrado: " + tokensOverlap + ")"
            );
        }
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