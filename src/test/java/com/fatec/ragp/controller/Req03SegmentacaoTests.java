package com.fatec.ragp.controller;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.segment.TextSegment;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class Req03SegmentacaoTests {

    private static final int MAX_SEGMENT_CHARS = 600;
    private static final int MAX_OVERLAP_CHARS = 100;

    private DocumentSplitter splitter;

    @BeforeEach
    void setUp() {
        splitter = DocumentSplitters.recursive(MAX_SEGMENT_CHARS, MAX_OVERLAP_CHARS);
    }

    @Test
    @DisplayName("Deve dividir documento longo garantindo que nenhum chunk exceda o limite máximo")
    void deveRespeitarLimiteMaximoPorChunk() {
        // Dado um documento longo que ultrapassa o limite de 600 caracteres
        String paragrafo = "A arquitetura RAG combina recuperação de informações com geração de texto por LLMs. "
                + "A etapa de indexação exige limpeza, segmentação coerente e geração de embeddings. ";
        String textoLongo = paragrafo.repeat(8); // ~1.300 caracteres

        Document documento = Document.from(textoLongo, Metadata.from("source", "manual_rag.pdf"));

        // Quando o documento é segmentado
        List<TextSegment> segmentos = splitter.split(documento);

        // Então deve gerar múltiplos fragmentos, todos dentro do limite
        assertTrue(segmentos.size() > 1, "O documento longo deveria ser dividido em mais de um chunk");

        for (int i = 0; i < segmentos.size(); i++) {
            TextSegment seg = segmentos.get(i);
            assertTrue(
                seg.text().length() <= MAX_SEGMENT_CHARS,
                "Chunk " + i + " excedeu o limite: " + seg.text().length() + " caracteres"
            );
            assertFalse(seg.text().isBlank(), "Nenhum chunk deve estar vazio");
        }
    }

    @Test
    @DisplayName("Deve manter documento curto em um único fragmento íntegro")
    void naoDeveFragmentarDocumentoCurto() {
        // Dado um documento curto (menor que 600 caracteres)
        String textoCurto = "Documento conciso sobre engenharia de requisitos declarativa para pipelines RAG.";
        Document documento = Document.from(textoCurto);

        // Quando o documento é segmentado
        List<TextSegment> segmentos = splitter.split(documento);

        // Então deve retornar exatamente um segmento com o texto original
        assertEquals(1, segmentos.size());
        assertEquals(textoCurto, segmentos.get(0).text());
    }

    @Test
    @DisplayName("Deve preservar metadados de origem e atribuir índice sequencial a cada chunk")
    void devePreservarMetadadosEOrdemSequencial() {
        // Dado um documento com metadado de origem
        String textoLongo = "Sentença de teste para validação de metadados e indexação. ".repeat(20);
        Metadata metadata = Metadata.from("source", "artigo_esbe.pdf").put("autor", "Edson");
        Document documento = Document.from(textoLongo, metadata);

        // Quando o documento é segmentado
        List<TextSegment> segmentos = splitter.split(documento);

        // Então cada segmento mantém a origem e possui o índice sequencial correto
        assertTrue(segmentos.size() > 1);
        for (int i = 0; i < segmentos.size(); i++) {
            Metadata segMeta = segmentos.get(i).metadata();
            assertEquals("artigo_esbe.pdf", segMeta.getString("source"));
            assertEquals("Edson", segMeta.getString("autor"));
            assertEquals(String.valueOf(i), segMeta.getString("index"));
        }
    }

    @ParameterizedTest(name = "maxSize={0}, overlap={1} deve manter todos os chunks <= {0}")
    @CsvSource({
        "200, 30",
        "400, 50",
        "600, 100"
    })
    @DisplayName("Deve respeitar diferentes configurações parametrizadas de chunk size e overlap")
    void deveValidarDiferentesConfiguracoes(int maxSize, int overlap) {
        DocumentSplitter customSplitter = DocumentSplitters.recursive(maxSize, overlap);
        String texto = "Engenharia de software baseada em evidências e avaliação de sistemas RAG. ".repeat(25);

        List<TextSegment> segmentos = customSplitter.split(Document.from(texto));

        assertTrue(segmentos.size() > 1);
        assertTrue(
            segmentos.stream().allMatch(s -> s.text().length() <= maxSize),
            "Todos os chunks devem respeitar o limite configurado de " + maxSize
        );
    }
}