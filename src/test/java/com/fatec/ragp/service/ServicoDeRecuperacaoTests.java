package com.fatec.ragp.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import org.junit.jupiter.api.Test;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;

class ServicoDeRecuperacaoTests {

    @Test
    void deveEnviarPerguntaAoRetrieverERetornarSegmentosNaOrdemDeRelevancia() {
        String pergunta = "Como funciona a indexação?";
        TextSegment primeiro = TextSegment.from("A indexação gera embeddings dos segmentos.");
        TextSegment segundo = TextSegment.from("Os embeddings são armazenados no repositório.");
        AtomicReference<Query> consultaRecebida = new AtomicReference<>();
        ContentRetriever retriever = consulta -> {
            consultaRecebida.set(consulta);
            return List.of(Content.from(primeiro), Content.from(segundo));
        };
        ServicoDeRecuperacao servico = new ServicoDeRecuperacao(retriever);

        List<TextSegment> resultado = servico.recuperarSegmentos(pergunta);

        assertEquals(pergunta, consultaRecebida.get().text());
        assertEquals(List.of(primeiro.text(), segundo.text()), resultado.stream().map(TextSegment::text).toList());
    }

    @Test
    void deveRejeitarPerguntaNulaOuEmBranco() {
        ServicoDeRecuperacao servico = new ServicoDeRecuperacao(consulta -> List.of());

        assertThrows(IllegalArgumentException.class, () -> servico.recuperarSegmentos(null));
        assertThrows(IllegalArgumentException.class, () -> servico.recuperarSegmentos("   "));
    }
}
