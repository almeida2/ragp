package com.fatec.ragp.service;

import java.io.InputStream;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.springframework.stereotype.Service;


import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.store.embedding.EmbeddingStoreIngestor;

/**
 * Responsavel por processar e indexar os documentos para que eles possam ser
 * posteriormente consultados pela IA.
 * Faz parte do Ciclo RAG - Etapa de INDEXAÇÃO.
 */
@Service
public class ServicoDeIndexacao {

    private final EmbeddingStoreIngestor ingestor;
    private final LimpezaDoDocumento limpezaDoDocumento;
    private final Logger logger = LogManager.getLogger(this.getClass());

    public ServicoDeIndexacao(EmbeddingStoreIngestor ingestor, LimpezaDoDocumento limpezaDoDocumento) {
        this.ingestor = ingestor;
        this.limpezaDoDocumento = limpezaDoDocumento;
    }

    public void ingestDocument(InputStream dataStream) {
        logger.info(">>>>>> Indexação (Indexing) - Iniciando...");
        try {
            Document rawDocument = new ApacheTikaDocumentParser().parse(dataStream);
            
            // Fase de limpeza
            Document cleanDocument = limpezaDoDocumento.clean(rawDocument);

            // Ingestão (DocumentSplitter -> EmbeddingModel -> EmbeddingStore)
            ingestor.ingest(cleanDocument);

            if (logger.isInfoEnabled()) {
                logger.info(
                    ">>>>>> ServicoDeIndexacao - Indexação concluída. Caracteres originais: {} | Caracteres limpos: {}",
                    rawDocument.text().length(),
                    cleanDocument.text().length()
                );
            }
        } catch (IllegalArgumentException e) {
            logger.warn(">>>>>> ServicoDeIndexacao - documento ignorado na limpeza: {}", e.getMessage());
            throw e;
        } catch (RuntimeException e) {
            logger.error(">>>>>> ServicoDeIndexacao - erro ao indexar o documento. {}", e.getMessage());
            throw e;
        }
    }
}