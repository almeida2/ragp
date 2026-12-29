package com.fatec.ragp.configuration;

import java.time.Duration;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import com.fasterxml.jackson.databind.ObjectMapper;

import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.chat.ChatLanguageModel;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.ollama.OllamaEmbeddingModel;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.rag.content.retriever.ContentRetriever;
import dev.langchain4j.rag.content.retriever.EmbeddingStoreContentRetriever;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

@Configuration
public class RagConfig {

    private final Logger logger = LogManager.getLogger(this.getClass());

    @Value("${app.ai.chat.base-url}")
    private String baseUrl;

    @Value("${app.ai.chat.api-key}")
    private String apiKey;

    @Value("${app.ai.chat.model-name}")
    private String chatModelName;

    @Value("${app.ai.chat.temperature:0.0}")
    private Double temperature;

    @Value("${app.ai.chat.timeout-seconds:180}")
    private Long timeoutSeconds;

    @Value("${app.ai.embedding.base-url:http://127.0.0.1:11434}")
    private String embeddingBaseUrl;

    @Value("${app.ai.embedding.model-name:bge-m3}")
    private String embeddingModelName;

    @Value("${app.ai.embedding.timeout-seconds:120}")
    private Long embeddingTimeoutSeconds;

    @Value("${app.ai.rag.max-results:3}")
    private Integer maxResults;

    @Value("${app.ai.rag.min-score:0.5}")
    private Double minScore;

    @Bean
    public EmbeddingStore<TextSegment> embeddingStore() {
        return new InMemoryEmbeddingStore<>();
    }

    @Bean
    public ChatLanguageModel chatLanguageModel() {
        logger.info(">>>>>> Configurando o modelo de chat: {}", chatModelName);
        return OpenAiChatModel.builder()
                .baseUrl(baseUrl)
                .apiKey(apiKey)
                .modelName(chatModelName)
                .temperature(temperature)
                .timeout(Duration.ofSeconds(timeoutSeconds))
                .maxRetries(1)
                .logRequests(true)
                .logResponses(true)
                .build();
    }

    /**
     * Configura o modelo de embedding multilíngue bge-m3 via Ollama local.
     * - Dimensão do vetor: 1024
     * - Janela de contexto: até 8192 tokens
     */
    @Bean
    public EmbeddingModel embeddingModel() {
        logger.info(">>>>>> Configurando modelo de embedding via Ollama: {} ({})",
                embeddingModelName, embeddingBaseUrl);
        return OllamaEmbeddingModel.builder()
                .baseUrl(embeddingBaseUrl)
                .modelName(embeddingModelName)
                .timeout(Duration.ofSeconds(embeddingTimeoutSeconds))
                .build();
    }

    @Bean
    public ContentRetriever contentRetriever(
            EmbeddingStore<TextSegment> embeddingStore,
            EmbeddingModel embeddingModel) {
        return EmbeddingStoreContentRetriever.builder()
                .embeddingStore(embeddingStore)
                .embeddingModel(embeddingModel)
                .maxResults(maxResults)
                .minScore(minScore)
                .build();
    }

    @Bean
    public ObjectMapper objectMapper() {
        return new ObjectMapper();
    }
}