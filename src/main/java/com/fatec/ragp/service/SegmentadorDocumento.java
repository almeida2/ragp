package com.fatec.ragp.service;

import java.util.ArrayList;
import java.util.List;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.onnx.HuggingFaceTokenizer;
import dev.langchain4j.model.embedding.EmbeddingModel;

/**
 * Segmenta documentos usando limites compatíveis com o modelo de embeddings Ollama bge-m3.
 * A segmentação combina proximidade semântica (semantic chunking) entre unidades de texto com limites seguros
 * de tamanho e overlap em tokens.
 */

@Component
public class SegmentadorDocumento {
    private final EmbeddingModel embeddingModel;
    private final HuggingFaceTokenizer tokenizer;
    private final int maxSegmentSizeInTokens;
    private final int maxOverlapSizeInTokens;
    private final double semanticSimilarityThreshold;
    private final Logger logger = LogManager.getLogger(this.getClass());
    @Autowired
    public SegmentadorDocumento(
            EmbeddingModel embeddingModel,
            @Value("${app.ai.rag.chunk-size:512}") int maxSegmentSizeInTokens,
            @Value("${app.ai.rag.chunk-overlap:50}") int maxOverlapSizeInTokens,
            @Value("${app.ai.rag.semantic-similarity-threshold:0.75}") double semanticSimilarityThreshold) {
        this.embeddingModel = embeddingModel;
        this.tokenizer = new HuggingFaceTokenizer();
        this.maxSegmentSizeInTokens = maxSegmentSizeInTokens;
        this.maxOverlapSizeInTokens = maxOverlapSizeInTokens;
        this.semanticSimilarityThreshold = semanticSimilarityThreshold;
    }
    /**
     * Extrai segmentos de texto de um documento, respeitando limites de tamanho e similaridade semântica.
     * @param documento O documento a ser segmentado.
     */

    public List<TextSegment> extrairSegmentos(Document documento) {
        if (documento == null || documento.text() == null || documento.text().isBlank()) {
            throw new IllegalArgumentException("Documento inválido ou vazio para segmentação.");
        }

        List<TextSegment> segmentos = new ArrayList<>();
        List<String> unidades = dividirEmUnidades(documento.text());  //chama o metodo para dividir em unidades
        List<String> chunkAtual = new ArrayList<>();
        Embedding embeddingAnterior = null;

        for (String unidade : unidades) {
            List<String> candidato = new ArrayList<>(chunkAtual);
            candidato.add(unidade);

            boolean excedeuLimite = tokenCount(String.join(" ", candidato)) > maxSegmentSizeInTokens;
            boolean mudouAssunto = false;
            if (!chunkAtual.isEmpty()) {
                if (!excedeuLimite) {
                    Embedding embeddingUnidade = gerarEmbedding(unidade);
                    String textoAtual = String.join(" ", chunkAtual);
                    Embedding embeddingAtual = embeddingAnterior != null
                            ? embeddingAnterior
                            : gerarEmbedding(textoAtual);
                   //analisa por similaridade de cosseno se houve mudança de assunto entre o embedding atual e o embedding da unidade
                   //queda brusca na similaridade (pico de distância) → indica uma transição de tema.
                    mudouAssunto = similaridadeCoseno(embeddingAtual, embeddingUnidade) < semanticSimilarityThreshold;
                    embeddingAnterior = embeddingUnidade;
                }
            } else {
                embeddingAnterior = gerarEmbedding(unidade);
            }

            if ((excedeuLimite || mudouAssunto) && !chunkAtual.isEmpty()) {
                adicionarSegmento(segmentos, String.join(" ", chunkAtual), documento);
                chunkAtual = obterOverlap(chunkAtual);
                if (!chunkAtual.isEmpty()) {
                    embeddingAnterior = gerarEmbedding(String.join(" ", chunkAtual));
                } else {
                    embeddingAnterior = null;
                }
            }

            candidato = new ArrayList<>(chunkAtual);
            candidato.add(unidade);
            chunkAtual = candidato;
        }

        if (!chunkAtual.isEmpty()) {
            adicionarSegmento(segmentos, String.join(" ", chunkAtual), documento);
        }

        return segmentos;
    }
    /**
     * Divide o texto em unidades menores com base em pontuação e quebras de linha.
     * Cada unidade é verificada para garantir que não exceda o limite máximo de tokens.
     * Se uma unidade for muito grande, ela será dividida em blocos menores.
     * @param texto O texto a ser dividido em unidades.
     * @return Lista de unidades de texto.
     */
    private List<String> dividirEmUnidades(String texto) {
        List<String> unidades = new ArrayList<>();
        String textoNormalizado = texto.trim();
        StringBuilder fraseAtual = new StringBuilder();
        
        logger.info(">>>>>> SegmentadorDocumento - Divide o texto em unidades menores com base em pontuação e quebras de linha....");
        for (int i = 0; i < textoNormalizado.length(); i++) {
            char caractere = textoNormalizado.charAt(i);
            fraseAtual.append(caractere);

            if (caractere == '.' || caractere == '!' || caractere == '?' || caractere == '\n' || caractere == '\r') {
                adicionarUnidade(unidades, fraseAtual.toString());
                fraseAtual.setLength(0);
            }
        }
        adicionarUnidade(unidades, fraseAtual.toString());

        return unidades;
    }
    /**
     * Adiciona uma unidade de texto à lista de unidades, garantindo que não exceda o limite máximo de tokens.
     * Se a unidade for muito grande, ela será dividida em blocos menores.
     * @param unidades
     * @param texto
     */
    private void adicionarUnidade(List<String> unidades, String texto) {
        logger.info(">>>>>> SegmentadorDocumento - Adiciona uma unidade de texto à lista de unidades...");
        String unidade = texto.trim();
        if (unidade.isEmpty()) {
            return;
        }

        if (tokenCount(unidade) <= maxSegmentSizeInTokens) {
            unidades.add(unidade);
        } else {
            List<String> palavras = List.of(unidade.split("\\s+"));
            List<String> bloco = new ArrayList<>();
            for (String palavra : palavras) {
                List<String> candidato = new ArrayList<>(bloco);
                candidato.add(palavra);
                if (tokenCount(String.join(" ", candidato)) <= maxSegmentSizeInTokens / 8) {
                    bloco = candidato;
                } else {
                    unidades.add(String.join(" ", bloco));
                    bloco = new ArrayList<>(List.of(palavra));
                }
            }
            if (!bloco.isEmpty()) {
                unidades.add(String.join(" ", bloco));
            }
        }
    }
    /**
     * Obtém o overlap entre unidades de texto, garantindo que o tamanho do overlap não exceda o limite máximo de tokens.
     * @param unidades
     * @return Lista de palavras que formam o overlap.
     */
    private List<String> obterOverlap(List<String> unidades) {
        String texto = String.join(" ", unidades);
        List<String> palavras = List.of(texto.split("\\s+"));
        List<String> overlapPalavras = new ArrayList<>();
        logger.info(">>>>>> SegmentadorDocumento - Obtém o overlap entre unidades de texto...");
        for (int i = palavras.size() - 1; i >= 0; i--) {
            List<String> candidato = new ArrayList<>();
            candidato.add(palavras.get(i));
            candidato.addAll(overlapPalavras);
            String textoCandidato = String.join(" ", candidato);
            if (tokenCount(textoCandidato) <= maxOverlapSizeInTokens) {
                overlapPalavras.clear();
                overlapPalavras.add(palavras.get(i));
                overlapPalavras.addAll(candidato.subList(1, candidato.size()));
            } else {
                break;
            }
        }

        return overlapPalavras.isEmpty()
                ? List.of()
                : List.of(String.join(" ", overlapPalavras));
    }
    /**
     * Gera um embedding para o texto fornecido usando o modelo de embeddings configurado.
     * @param texto O texto para o qual o embedding será gerado.
     * @return O embedding gerado.
     */
    private Embedding gerarEmbedding(String texto) {
        logger.info(">>>>>> SegmentadorDocumento - Gera um embedding (vetor) para o texto fornecido....");
        return embeddingModel.embedAll(List.of(TextSegment.from(texto))).content().get(0);
    }
    /**
     * Calcula a similaridade do cosseno entre dois embeddings e divide onde houver mudança de assunto (semantic chunking).
     * Diferente da divisão fixa (por número de caracteres ou tokens), onde um parágrafo ou raciocínio pode ser cortado ao meio, 
     * a segmentação semântica respeita a coesão do significado.
     * @param primeiro O primeiro embedding.
     * @param segundo O segundo embedding.
     * @return A similaridade do cosseno entre os dois embeddings.
     * 
     */
    private double similaridadeCoseno(Embedding primeiro, Embedding segundo) {
        float[] vetorA = primeiro.vector();
        float[] vetorB = segundo.vector();
        int tamanho = Math.min(vetorA.length, vetorB.length);

        double produto = 0.0;
        double normaA = 0.0;
        double normaB = 0.0;
        for (int i = 0; i < tamanho; i++) {
            produto += vetorA[i] * vetorB[i];
            normaA += vetorA[i] * vetorA[i];
            normaB += vetorB[i] * vetorB[i];
        }

        if (normaA == 0.0 || normaB == 0.0) {
            return 0.0;
        }
        return produto / (Math.sqrt(normaA) * Math.sqrt(normaB));
    }
    /**
     * Conta o número de tokens em um texto usando o tokenizer configurado.
     * @param texto O texto para o qual contar os tokens.
     * @return O número de tokens no texto.
     */
    private int tokenCount(String texto) {
        return tokenizer.estimateTokenCountInText(texto);
    }
    /**
     * Adiciona um segmento de texto à lista de segmentos, preservando os metadados do documento original.
     * @param segmentos A lista de segmentos onde o novo segmento será adicionado.
     */
    private void adicionarSegmento(List<TextSegment> segmentos, String texto, Document documento) {
        var metadata = documento.metadata().copy();
        metadata.put("index", String.valueOf(segmentos.size()));
        segmentos.add(TextSegment.from(texto, metadata));
    }
}