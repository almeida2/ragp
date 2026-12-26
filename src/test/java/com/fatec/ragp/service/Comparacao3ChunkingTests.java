package com.fatec.ragp.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;

import org.junit.jupiter.api.DisplayName;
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

class Comparacao3ChunkingTests {

    @Test
    @DisplayName("Deve comprovar que chunking por tokens evita truncamento e gera score maior que caracteres")
    void demonstrarTruncamentoEntreTokens260E285() {
        EmbeddingModel embeddingModel = new AllMiniLmL6V2EmbeddingModel();
        HuggingFaceTokenizer tokenizer = new HuggingFaceTokenizer();

        // 1. Constrói um prefixo neutro em português até atingir ~260 tokens
        StringBuilder sb = new StringBuilder();
        String fraseBase = "O serviço Spring Boot processa requisições REST e registra métricas no Micrometer. ";
        while (tokenizer.estimateTokenCountInText(sb.toString()) < 260) {
            sb.append(fraseBase);
        }

        int tokensAntesDaRegra = tokenizer.estimateTokenCountInText(sb.toString());

        // 2. Insere a regra crítica exatamente após o token 260
        String regraCritica = "Regra HTTP 504: acionar Dead Letter Queue.";
        sb.append(regraCritica);

        String textoFinal = sb.toString();
        int tokensTotais = tokenizer.estimateTokenCountInText(textoFinal);

        assertTrue(tokensAntesDaRegra >= 256,
                "A regra crítica deve iniciar após o limite de 256 tokens do modelo.");
        assertTrue(textoFinal.length() <= 1200,
                "O texto deve caber em um único chunk de 1000 caracteres para isolar o truncamento.");

        Document documento = Document.from(textoFinal);

        // Estratégia A: Por caracteres (1200 chars -> 1 único chunk > 256 tokens)
        DocumentSplitter splitterCaracteres = DocumentSplitters.recursive(1200, 100);
        List<TextSegment> chunksChar = splitterCaracteres.split(documento);
        EmbeddingStore<TextSegment> storeCaracteres = indexar(chunksChar, embeddingModel);

        // Estratégia B: Por tokens (200 tokens -> 2 chunks <= 256 tokens)
        DocumentSplitter splitterTokens = DocumentSplitters.recursive(200, 30, tokenizer);
        List<TextSegment> chunksToken = splitterTokens.split(documento);
        EmbeddingStore<TextSegment> storeTokens = indexar(chunksToken, embeddingModel);

        String pergunta = "O que fazer quando ocorrer HTTP 504?";
        String termoEsperado = "Dead Letter Queue";

        EmbeddingMatch<TextSegment> melhorChar = buscarMelhor(storeCaracteres, pergunta, embeddingModel);
        EmbeddingMatch<TextSegment> melhorToken = buscarMelhor(storeTokens, pergunta, embeddingModel);

        int tokensMelhorChar = tokenizer.estimateTokenCountInText(melhorChar.embedded().text());
        int tokensMelhorToken = tokenizer.estimateTokenCountInText(melhorToken.embedded().text());

        // === ASSERÇÕES JUNIT 5 ===

        // 1. Confirma a quantidade de chunks gerados por cada estratégia
        assertEquals(1, chunksChar.size(),
                "A estratégia por caracteres deveria gerar apenas 1 chunk.");
        assertEquals(2, chunksToken.size(),
                "A estratégia por tokens deveria dividir o documento em 2 chunks.");

        // 2. Confirma que o chunk por caracteres extrapolou 256 tokens (truncamento)
        //    e que o chunk por tokens respeitou o limite seguro
        assertTrue(tokensMelhorChar > 256,
                "Esperava que o chunk por caracteres ultrapassasse 256 tokens. Atual: " + tokensMelhorChar);
        assertTrue(tokensMelhorToken <= 200,
                "Esperava que o chunk por tokens respeitasse o limite de 200 tokens. Atual: " + tokensMelhorToken);

        // 3. Confirma que o texto recuperado pela estratégia por tokens contém a resposta esperada
        assertTrue(melhorToken.embedded().text().contains(termoEsperado),
                "O chunk recuperado por tokens deve conter '" + termoEsperado + "'.");

        // 4. Valida automaticamente que o score semântico por tokens é maior que o do chunk truncado
        assertTrue(melhorToken.score() > melhorChar.score(),
                String.format("Esperava score por tokens (%.4f) maior que por caracteres truncado (%.4f).",
                        melhorToken.score(), melhorChar.score()));

        System.out.printf("OK! Score tokens: %.4f (%d tokens) > Score caracteres: %.4f (%d tokens)%n",
                melhorToken.score(), tokensMelhorToken, melhorChar.score(), tokensMelhorChar);
    }

    private EmbeddingStore<TextSegment> indexar(
            List<TextSegment> segmentos,
            EmbeddingModel embeddingModel) {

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
}