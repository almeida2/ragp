package com.fatec.ragp.service;

import java.util.List;

import org.springframework.stereotype.Component;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.segment.TextSegment;

@Component
public class Segmentacao {

    private static final int MAX_SEGMENT_SIZE_IN_CHARS = 500;
    private static final int MAX_OVERLAP_SIZE_IN_CHARS = 50;

    private final DocumentSplitter splitter;

    public Segmentacao() {
        this.splitter = DocumentSplitters.recursive(
            MAX_SEGMENT_SIZE_IN_CHARS,
            MAX_OVERLAP_SIZE_IN_CHARS
        );
    }

    public List<TextSegment> segmentar(Document documento) {
        if (documento == null || documento.text() == null || documento.text().isBlank()) {
            throw new IllegalArgumentException("Documento inválido ou vazio para segmentação.");
        }
        return splitter.split(documento);
    }
}