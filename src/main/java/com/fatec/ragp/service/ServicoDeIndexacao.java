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
    private final Logger logger = LogManager.getLogger(this.getClass());

    public ServicoDeIndexacao(EmbeddingStoreIngestor ingestor) {
        this.ingestor = ingestor;
    }

    /**
     * Método responsável por processar e indexar os documentos para que eles possam
     * ser posteriormente consultados pelo modulo de recuperação de informações.
     * O ApacheTikaDocumentParser identifica se é pdf, docx. É responsável por
     * extrair o texto do documento.
     * O EmbeddingStoreIngestor é responsável por indexar o documento.
     * 
     * @param dataStream
     */
    public void ingestDocument(InputStream dataStream) {
        logger.info(">>>>>> Indexação (Indexing) - Iniciando...");
        try {
            Document document = new ApacheTikaDocumentParser().parse(dataStream);
            ingestor.ingest(document);
            if (logger.isInfoEnabled()) {
                logger.info(
                        ">>>>>> ServiceDeIndexacao - Indexação concluída. Caracteres ingeridos: {}",
                        document.text().length());
            }
        } catch (RuntimeException e) {
            logger.error(">>>>>> ServiceDeIndexacao - erro ao indexar o documento. {}", e.getMessage());
            throw e;
        } catch (Exception e) {
            logger.error(">>>>>> ServiceDeIndexacao - erro inesperado durante a indexação. {}", e.getMessage());
            throw e;
        }
    }
}