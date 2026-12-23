package com.fatec.ragp.controller;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import com.fatec.ragp.service.Segmentacao;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class Req03SegmentacaoTests {

    private static final int LIMITE_MAXIMO_ESPERADO = 500;

    private Segmentacao segmentacao;

    @BeforeEach
    void setUp() {
        segmentacao = new Segmentacao();
    }

    @Test
    @DisplayName("Deve dividir documento longo em múltiplos chunks respeitando o limite de 500 caracteres")
    void deveSegmentarDocumentoLongoRespeitandoLimiteMaximo() {
        // Dado um documento longo (> 500 caracteres)
        String paragrafo = "A arquitetura RAG combina recuperação de informações com geração de texto por LLMs. "
                + "A etapa de indexação exige limpeza, segmentação coerente e geração de embeddings. ";
        String textoLongo = paragrafo.repeat(8); // ~1.300 caracteres
        Document documento = Document.from(textoLongo, Metadata.from("source", "manual_rag.pdf"));

        // Quando o serviço de segmentação é executado
        List<TextSegment> segmentos = segmentacao.segmentar(documento);

        // Então deve gerar múltiplos chunks válidos dentro do limite da regra de negócio
        assertTrue(segmentos.size() > 1, "Documento longo deveria ser dividido em mais de um segmento");

        for (int i = 0; i < segmentos.size(); i++) {
            String textoChunk = segmentos.get(i).text();
            assertFalse(textoChunk.isBlank(), "O segmento " + i + " não deve estar vazio");
            assertTrue(
                textoChunk.length() <= LIMITE_MAXIMO_ESPERADO,
                "O segmento " + i + " excedeu o limite de " + LIMITE_MAXIMO_ESPERADO + " caracteres: " + textoChunk.length()
            );
        }
    }

    @Test
    @DisplayName("Deve manter documento curto em um único segmento íntegro")
    void naoDeveFragmentarDocumentoCurto() {
        // Dado um documento curto (<= 500 caracteres)
        String textoCurto = "Documento conciso sobre engenharia de requisitos declarativa para pipelines RAG.";
        Document documento = Document.from(textoCurto);

        // Quando o serviço de segmentação é executado
        List<TextSegment> segmentos = segmentacao.segmentar(documento);

        // Então deve retornar apenas um segmento idêntico ao original
        assertEquals(1, segmentos.size());
        assertEquals(textoCurto, segmentos.get(0).text());
    }

    @Test
    @DisplayName("Deve preservar metadados de origem e atribuir índice sequencial a cada segmento")
    void devePreservarMetadadosEOrdemSequencial() {
        // Dado um documento com metadados que será dividido
        String textoLongo = "Sentença de teste para validação de metadados e indexação. ".repeat(20);
        Metadata metadata = Metadata.from("source", "artigo_esbe.pdf").put("autor", "Edson");
        Document documento = Document.from(textoLongo, metadata);

        // Quando o serviço de segmentação é executado
        List<TextSegment> segmentos = segmentacao.segmentar(documento);

        // Então cada segmento deve herdar os metadados e receber o índice sequencial correto
        assertTrue(segmentos.size() > 1);
        for (int i = 0; i < segmentos.size(); i++) {
            Metadata segMeta = segmentos.get(i).metadata();
            assertEquals("artigo_esbe.pdf", segMeta.getString("source"));
            assertEquals("Edson", segMeta.getString("autor"));
            assertEquals(String.valueOf(i), segMeta.getString("index"));
        }
    }

   @Test
    @DisplayName("Deve garantir continuidade de contexto (overlap) entre segmentos adjacentes")
    void deveAplicarOverlapEntreSegmentosAdjacentes() {
        // Dado um documento com sentenças curtas (menores que o overlap de 50 chars)
        StringBuilder sb = new StringBuilder();
        for (int i = 1; i <= 30; i++) {
            sb.append("Frase curta numero ").append(i).append(". ");
        }
        Document documento = Document.from(sb.toString().trim());

        // Quando o serviço de segmentação é executado
        List<TextSegment> segmentos = segmentacao.segmentar(documento);

        // Então o final do primeiro segmento deve se repetir no início do segundo
        assertTrue(segmentos.size() >= 2, "Deveria gerar ao menos dois segmentos");

        String primeiroChunk = segmentos.get(0).text();
        String segundoChunk = segmentos.get(1).text();

        // Pega a última frase completa do primeiro chunk
        String[] frasesPrimeiro = primeiroChunk.split("\\.\\s*");
        String ultimaFraseDoPrimeiro = frasesPrimeiro[frasesPrimeiro.length - 1].trim();

        assertTrue(
            segundoChunk.contains(ultimaFraseDoPrimeiro),
            "Esperava overlap com '" + ultimaFraseDoPrimeiro + "'. Segundo chunk começou com: "
                + segundoChunk.substring(0, Math.min(80, segundoChunk.length()))
        );
        System.out.println("Overlap verificado: '" + ultimaFraseDoPrimeiro + "'" + " | Segundo chunk: '" + segundoChunk.substring(0, Math.min(80, segundoChunk.length())) + "'");
    }
}