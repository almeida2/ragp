package com.fatec.ragp.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.io.ByteArrayInputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.output.Response;
import dev.langchain4j.store.embedding.EmbeddingStore;

class ServicoDeIndexacaoTests {

    @Test
    void deveGerarEmbeddingsEmLotesEArmazenarTodosOsChunks() {
        Limpeza limpeza = mock(Limpeza.class);
        SegmentadorDocumento segmentador = mock(SegmentadorDocumento.class);
        EmbeddingModel embeddingModel = mock(EmbeddingModel.class);
        @SuppressWarnings("unchecked")
        EmbeddingStore<TextSegment> embeddingStore = mock(EmbeddingStore.class);
        List<Integer> tamanhosDosLotes = new ArrayList<>();
        List<TextSegment> segmentos = List.of(
                TextSegment.from("chunk 1"),
                TextSegment.from("chunk 2"),
                TextSegment.from("chunk 3"),
                TextSegment.from("chunk 4"),
                TextSegment.from("chunk 5"),
                TextSegment.from("chunk 6"),
                TextSegment.from("chunk 7"),
                TextSegment.from("chunk 8"),
                TextSegment.from("chunk 9"),
                TextSegment.from("chunk 10"),
                TextSegment.from("chunk 11"));

        when(limpeza.clean(any(Document.class))).thenReturn(Document.from("documento limpo"));
        when(segmentador.extrairSegmentos(any(Document.class))).thenReturn(segmentos);
        when(embeddingModel.embedAll(anyList())).thenAnswer(invocation -> {
            List<TextSegment> lote = invocation.getArgument(0);
            tamanhosDosLotes.add(lote.size());
            return Response.from(lote.stream()
                    .map(segmento -> Embedding.from(new float[]{1.0f}))
                    .toList());
        });

        ServicoDeIndexacao servico = new ServicoDeIndexacao(
                limpeza, segmentador, embeddingModel, embeddingStore);
        servico.ingestDocument(new ByteArrayInputStream(
                "documento original".getBytes(StandardCharsets.UTF_8)));

        assertEquals(List.of(5, 5, 1), tamanhosDosLotes);
        verify(embeddingStore, times(1)).addAll(anyList(), eq(segmentos));
    }
}
