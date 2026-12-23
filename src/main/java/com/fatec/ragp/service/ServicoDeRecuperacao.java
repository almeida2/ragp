package com.fatec.ragp.service;

import java.util.List;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.springframework.stereotype.Service;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.rag.content.Content;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.query.Query;

/**
 * Recupera os segmentos mais relevantes para uma pergunta usando o retriever configurado no RagConfig.
 */
@Service
public class ServicoDeRecuperacao {

    private final ContentRetriever contentRetriever;
    private final Logger logger = LogManager.getLogger(this.getClass());

    public ServicoDeRecuperacao(ContentRetriever contentRetriever) {
        this.contentRetriever = contentRetriever;
    }

    public List<TextSegment> recuperarSegmentos(String pergunta) {
        if (pergunta == null || pergunta.isBlank()) {
            throw new IllegalArgumentException("A pergunta não pode ser nula ou vazia.");
        }

        logger.info(">>>>>> Recuperação - Iniciando busca por similaridade.");
        List<Content> conteudos = contentRetriever.retrieve(Query.from(pergunta));
        List<TextSegment> segmentos = conteudos.stream()
                .map(Content::textSegment)
                .toList();
        logger.info(">>>>>> Recuperação - {} segmento(s) relevante(s) encontrado(s).", segmentos.size());

        return segmentos;
    }
}
