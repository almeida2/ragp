package com.fatec.ragp.service;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.segment.TextSegment;

import java.util.List;
/**
 * Objetivo: dividir um documento inteiro (Document) em fragmentos menores (TextSegment)  
 * processo conhecido como chunking — para que o conteúdo possa ser processado com eficiência 
 * por modelos de embedding e recuperado com precisão em uma aplicação RAG.
 */
public class Segmentacao {

    public List<TextSegment> segmentar(Document documento) {
        // 1. Define o tamanho máximo do chunk e o overlap (em caracteres ou tokens)
        int maxSegmentSizeInChars = 500;
        int maxOverlapSizeInChars = 50;

        // 2. Cria o splitter recursivo
        DocumentSplitter splitter = DocumentSplitters.recursive(
            maxSegmentSizeInChars,
            maxOverlapSizeInChars
        );

        // 3. Executa a fragmentação preservando automaticamente os metadados do Document
        return splitter.split(documento);
    }
}