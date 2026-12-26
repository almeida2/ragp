package com.fatec.ragp.service;

import java.util.List;

import org.springframework.stereotype.Component;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.onnx.HuggingFaceTokenizer; // ou TokenCountEstimator

/**
 * Classe responsável por segmentar documentos em partes menores (chunks) para facilitar a indexação e recuperação.
 * Utiliza um tokenizador compatível com BERT/WordPiece para garantir que os segmentos respeitem limites de tamanho 
 * em tokens, evitando cortes abruptos no meio de palavras ou frases.
 * A segmentação é feita de forma recursiva, permitindo sobreposição entre os segmentos para manter contexto e melhorar 
 * a qualidade das respostas geradas posteriormente.
 * Como o AllMiniLmL6V2EmbeddingModel tem uma janela de contexto de 256 tokens, usar 200 tokens de tamanho máximo e 30 tokens 
 * de overlap oferece uma folga segura de 56 tokens (absorvendo tokens especiais como [CLS] e [SEP] adicionados pelo modelo 
 * e eventuais variações de tokenização).
 */

@Component
public class SegmentadorDocumento {

    

    private static final int MAX_SEGMENT_SIZE_IN_TOKENS = 200;
    private static final int MAX_OVERLAP_SIZE_IN_TOKENS = 30;

    private final DocumentSplitter splitter;

    public SegmentadorDocumento() {
        // Tokenizador compatível com BERT/WordPiece (mesma família do all-MiniLM-L6-v2)
        // ele garante que o texto chegue ao modelo de embedding íntegro, bem fatiado e na mesma "língua" estrutural que o modelo espera.
        HuggingFaceTokenizer tokenizer = new HuggingFaceTokenizer();

        this.splitter = DocumentSplitters.recursive(
            MAX_SEGMENT_SIZE_IN_TOKENS,
            MAX_OVERLAP_SIZE_IN_TOKENS,
            tokenizer
        );
    }

    public List<TextSegment> extrairSegmentos(Document documento) {
        if (documento == null || documento.text() == null || documento.text().isBlank()) {
            throw new IllegalArgumentException("Documento inválido ou vazio para segmentação.");
        }
        // a segmentação é feita de forma recursiva, respeitando o limite de tokens (200) e permitindo sobreposição entre os segmentos (30)
        return splitter.split(documento);
    }
}