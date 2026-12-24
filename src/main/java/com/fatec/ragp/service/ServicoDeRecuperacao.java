package com.fatec.ragp.service;

import java.util.List;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingSearchResult;
import dev.langchain4j.store.embedding.EmbeddingStore;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

@Service
public class ServicoDeRecuperacao {

    private final EmbeddingStore<TextSegment> embeddingStore;
    private final EmbeddingModel embeddingModel;
    private final int maxResults;
    private final double minScore;
    private final Logger logger = LogManager.getLogger(this.getClass());

    public ServicoDeRecuperacao(
            EmbeddingStore<TextSegment> embeddingStore,
            EmbeddingModel embeddingModel,
            @Value("${rag.search.max-results:3}") int maxResults,
            @Value("${rag.search.min-score:0.80}") double minScore) {
        this.embeddingStore = embeddingStore;
        this.embeddingModel = embeddingModel;
        this.maxResults = maxResults;
        this.minScore = minScore;
    }

    public List<EmbeddingMatch<TextSegment>> recuperarSegmentos(String pergunta) {
        if (pergunta == null || pergunta.isBlank()) {
            throw new IllegalArgumentException("A pergunta não pode ser nula ou vazia.");
        }

        logger.info(">>>>>> Recuperação - Gerando embedding da pergunta (maxResults={}, minScore={}).", maxResults, minScore);

        Embedding queryEmbedding = embeddingModel.embed(pergunta).content();

        EmbeddingSearchRequest searchRequest = EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(maxResults)
                .minScore(minScore)
                .build();
        // Realiza a busca no EmbeddingStore recuperando o texto que tem similaridade com o 
        // vetor incorporado da pergunta do usuário.
        EmbeddingSearchResult<TextSegment> resultado = embeddingStore.search(searchRequest);
        List<EmbeddingMatch<TextSegment>> matches = resultado.matches();

        logger.info(">>>>>> Recuperação - {} segmento(s) relevante(s) encontrado(s).", matches.size());

        return matches;
    }
}