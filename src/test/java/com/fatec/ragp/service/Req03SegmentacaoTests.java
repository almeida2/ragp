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

class Req03SegmentacaoTests {

    private Segmentacao segmentacao;

    @BeforeEach
    void setUp() {
        segmentacao = new Segmentacao();
    }

    @Test
    @DisplayName("Deve gerar um único chunk para documento menor que 500 caracteres")
    void deveGerarUmUnicoChunkParaTextoCurto() {
        String texto = "Texto curto para validar a segmentação sem divisão.";
        Document documento = Document.from(texto, Metadata.from("origem", "manual.pdf"));

        List<TextSegment> segmentos = segmentacao.segmentar(documento);

        assertEquals(1, segmentos.size());
        assertEquals(texto, segmentos.get(0).text());
        assertEquals("manual.pdf", segmentos.get(0).metadata().getString("origem"));
    }

    @Test
    @DisplayName("Deve dividir documento longo em múltiplos chunks respeitando o limite máximo")
    void deveDividirTextoLongoEmMultiplosChunks() {
        String paragrafo = "Engenharia de software aplicada a sistemas de geração aumentada por recuperação. ";
        String textoLongo = paragrafo.repeat(15); // > 1200 caracteres
        Document documento = Document.from(textoLongo);

        List<TextSegment> segmentos = segmentacao.segmentar(documento);

        assertTrue(segmentos.size() > 1, "Esperava múltiplos segmentos para texto longo");
        for (TextSegment segmento : segmentos) {
            assertFalse(segmento.text().isBlank());
            assertTrue(segmento.text().length() <= 500,
                    "Chunk excedeu 500 caracteres: " + segmento.text().length());
        }
    }

    @Test
    @DisplayName("Deve lançar IllegalArgumentException quando documento for nulo")
    void deveLancarExcecaoParaDocumentoNulo() {
        assertThrows(IllegalArgumentException.class, () -> segmentacao.segmentar(null));
    }

    @ParameterizedTest
    @ValueSource(strings = {"", "   ", "\n\t"})
    @DisplayName("Deve lançar IllegalArgumentException quando texto do documento for vazio ou em branco")
    void deveLancarExcecaoParaTextoEmBranco(String textoInvalido) {
        Document documento = mock(Document.class);
        when(documento.text()).thenReturn(textoInvalido);

        assertThrows(IllegalArgumentException.class, () -> segmentacao.segmentar(documento));
    }
}