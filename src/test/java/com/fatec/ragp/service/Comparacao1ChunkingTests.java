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

class Comparacao1ChunkingTests {

    @Test
    void compararScoresCaracteresVsTokens() {
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        HuggingFaceTokenizer tokenizer = new HuggingFaceTokenizer();

        // Documento propositalmente denso em símbolos/siglas/termos técnicos,
        // onde 1000 caracteres facilmente ultrapassam 256 tokens (gerando truncamento)
        String textoTecnico = """
            A arquitetura de microsserviços utiliza Spring Boot 3.x, APIs RESTful com JSON e DTOs imutáveis.
            Para garantir qualidade, aplicamos testes automatizados com JUnit 5, Testcontainers, PITest e JaCoCo.
            A observabilidade é monitorada via Micrometer e Prometheus, coletando latência p95 e throughput.
            Nos endpoints críticos de autenticação, utilizamos Spring Security com BCrypt e controle de sessão stateless.
            Regra de exceção crítica: em caso de timeout no gateway de pagamento (HTTP 504), o sistema deve acionar
            o padrão Circuit Breaker e publicar o evento na fila de Dead Letter Queue (DLQ) para reprocessamento.
            """.repeat(3);

        Document documento = Document.from(textoTecnico);

        // Estratégia A: Por caracteres (1000 chars pode exceder 256 tokens e truncar o final!)
        DocumentSplitter splitterCaracteres = DocumentSplitters.recursive(1000, 100);
        EmbeddingStore<TextSegment> storeCaracteres = indexar(documento, splitterCaracteres, embeddingModel);

        // Estratégia B: Por tokens com HuggingFaceTokenizer (seguro abaixo de 256 tokens)
        DocumentSplitter splitterTokens = DocumentSplitters.recursive(200, 30, tokenizer);
        EmbeddingStore<TextSegment> storeTokens = indexar(documento, splitterTokens, embeddingModel);

        // Consulta mirando exatamente na regra que fica mais ao final do bloco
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
        System.out.printf("Recuperou '%s'? %s%n", termoEsperado, contemResposta ? "SIM" : "NÃO (truncado ou diluído)");
    }
}
