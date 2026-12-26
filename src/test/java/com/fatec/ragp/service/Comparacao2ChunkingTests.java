package com.fatec.ragp.service;

import java.util.List;

import org.junit.jupiter.api.Test;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.HuggingFaceTokenizer;
import dev.langchain4j.model.embedding.onnx.allminilml6v2.AllMiniLmL6V2EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.inmemory.InMemoryEmbeddingStore;

class Comparacao2ChunkingTests {

    @Test
    void demonstrarTruncamentoSilencioso() {
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        HuggingFaceTokenizer tokenizer = new HuggingFaceTokenizer();

        // Texto ÚNICO (sem repeat) com ~300+ tokens e < 1000 chars.
        // A regra crítica aparece APENAS nos últimos tokens (além do limite de 256).
        String textoUnico = """
            A arquitetura de microsserviços utiliza Spring Boot 3.x, APIs RESTful com JSON e DTOs imutáveis.
            Para garantir qualidade contínua, aplicamos testes automatizados com JUnit 5, Testcontainers, PITest e JaCoCo.
            A observabilidade é monitorada via Micrometer e Prometheus, coletando latência p95, p99 e throughput diário.
            Nos endpoints de autenticação e autorização, utilizamos Spring Security com BCrypt e sessão stateless.
            O pipeline de CI/CD executa análise estática com Checkstyle e SonarQube antes de publicar o artefato Maven.
            O banco de dados relacional PostgreSQL mantém índices compostos para consultas analíticas e relatórios.
            Todos os serviços expõem endpoints de health check e readiness para orquestração automatizada de containers.
            Em cenários de alta concorrência, o pool de conexões HikariCP é ajustado conforme a carga de requisições.
            Regra de exceção crítica: em caso de timeout no gateway de pagamento (HTTP 504), o sistema deve acionar
            o padrão Circuit Breaker e publicar o evento na fila de Dead Letter Queue (DLQ) para reprocessamento.
            """;

        int totalTokens = tokenizer.estimateTokenCountInText(textoUnico);
        System.out.printf("Documento completo: %d chars | %d tokens%n%n", textoUnico.length(), totalTokens);

        Document documento = Document.from(textoUnico);

        // Estratégia A: Por caracteres (1000 chars -> gera 1 único chunk com > 256 tokens, truncando o final!)
        DocumentSplitter splitterCaracteres = DocumentSplitters.recursive(1000, 100);
        EmbeddingStore<TextSegment> storeCaracteres = indexar(documento, splitterCaracteres, embeddingModel);

        // Estratégia B: Por tokens (200 tokens -> divide em 2 chunks, ambos <= 256 tokens, sem truncamento!)
        DocumentSplitter splitterTokens = DocumentSplitters.recursive(200, 30, tokenizer);
        EmbeddingStore<TextSegment> storeTokens = indexar(documento, splitterTokens, embeddingModel);

        String pergunta = "O que fazer quando ocorrer HTTP 504 no gateway de pagamento?";
        String termoEsperado = "Dead Letter Queue";

        EmbeddingMatch<TextSegment> melhorChar = buscarMelhor(storeCaracteres, pergunta, embeddingModel);
        EmbeddingMatch<TextSegment> melhorToken = buscarMelhor(storeTokens, pergunta, embeddingModel);

        System.out.println("=== RESULTADO: CHUNKING POR CARACTERES ===");
        imprimirResultado(melhorChar, termoEsperado, tokenizer);

        System.out.println("\n=== RESULTADO: CHUNKING POR TOKENS (HuggingFaceTokenizer) ===");
        imprimirResultado(melhorToken, termoEsperado, tokenizer);
    }

    private EmbeddingStore<TextSegment> indexar(
            Document documento,
            DocumentSplitter splitter,
            EmbeddingModel embeddingModel) {

        List<TextSegment> segmentos = splitter.split(documento);
        List<Embedding> embeddings = embeddingModel.embedAll(segmentos).content();

        EmbeddingStore<TextSegment> store = new InMemoryEmbeddingStore<>();
        store.addAll(embeddings, segmentos);
        return store;
    }

    private EmbeddingMatch<TextSegment> buscarMelhor(
            EmbeddingStore<TextSegment> store,
            String query,
            EmbeddingModel embeddingModel) {

        Embedding queryEmbedding = embeddingModel.embed(query).content();
        EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
                .queryEmbedding(queryEmbedding)
                .maxResults(1)
                .build();

        return store.search(request).matches().get(0);
    }

    private void imprimirResultado(
            EmbeddingMatch<TextSegment> match,
            String termoEsperado,
            HuggingFaceTokenizer tokenizer) {

        String texto = match.embedded().text();
        int tokens = tokenizer.estimateTokenCountInText(texto);
        boolean contemResposta = texto.contains(termoEsperado);

        System.out.printf("Score de similaridade: %.4f%n", match.score());
        System.out.printf("Tamanho do chunk: %d chars | %d tokens%n", texto.length(), tokens);
        System.out.printf("Recuperou '%s'? %s%n", termoEsperado, contemResposta ? "SIM" : "NÃO");
        if (tokens > 256) {
            System.out.printf("ATENÇÃO: Chunk excedeu 256 tokens — %d tokens finais foram truncados no embedding!%n",
                    tokens - 256);
        }
    }
}