package com.fatec.ragp.service;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.springframework.stereotype.Service;

import dev.langchain4j.data.document.BlankDocumentException;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingStore;

@Service
public class ServicoDeIndexacao {
    private static final int EMBEDDING_BATCH_SIZE = 5;

    private final Limpeza limpezaDoDocumento;
    private final SegmentadorDocumento segmentacao;
    private final EmbeddingModel embeddingModel;
    private final EmbeddingStore<TextSegment> embeddingStore;
    private final Logger logger = LogManager.getLogger(this.getClass());
    /**
     * Construtor da classe ServicoDeIndexacao - injecao de dependencia dos beans configurados no RagConfig
     */
    public ServicoDeIndexacao(Limpeza limpezaDoDocumento, SegmentadorDocumento segmentacao, EmbeddingModel embeddingModel, EmbeddingStore<TextSegment> embeddingStore) {
        this.limpezaDoDocumento = limpezaDoDocumento;
        this.segmentacao = segmentacao;
        this.embeddingModel = embeddingModel;
        this.embeddingStore = embeddingStore;
    }

    public void ingestDocument(InputStream dataStream) {
        logger.info(">>>>>> Indexação (Indexing) - Iniciando...");
        try {
            // pipeline RAG (Parseamento -> Limpeza -> Segmentacao -> EmbeddingModel -> EmbeddingStore)
            // 1. Parse do documento
            Document rawDocument = new ApacheTikaDocumentParser().parse(dataStream);
            
            // 2. Limpeza
            Document cleanDocument = limpezaDoDocumento.clean(rawDocument);
            
            // 3. Segmentação (DocumentSplitter)
            logger.warn(">>>>>> Segmentação do documento em chunks ...");
            List<TextSegment> segments = segmentacao.extrairSegmentos(cleanDocument);
            logger.info("Total de chunks gerados: {}", segments.size());
            if (!segments.isEmpty()) {
                logger.info("Tamanho (chars) do primeiro chunk: {}", segments.get(0).text().length());
            }
            // 4. Geração de Embeddings (EmbeddingModel) vetorização do texto sob consulta
            List<Embedding> embeddings = gerarEmbeddings(segments);
            logger.warn(">>>>>> Incorporacao dos embeddings ...");
            // 5. Armazenamento (EmbeddingStore) armazenamento dos vetores no componente de memoria
            embeddingStore.addAll(embeddings, segments);
            logger.warn(">>>>>> Armazenamento na memoria ...");
            if (logger.isInfoEnabled()) {
                logger.info(
                    ">>>>>> ServicoDeIndexacao - Indexação concluída. Originais: {} | Limpos: {} | Chunks: {}",
                    rawDocument.text().length(),
                    cleanDocument.text().length(),
                    segments.size()
                );
            }
        } catch (BlankDocumentException e) {
            logger.warn(">>>>>> ServicoDeIndexacao - documento ignorado na limpeza/segmentação: {}", e.getMessage());
            throw new IllegalArgumentException("O PDF não possui texto extraível. Envie um PDF pesquisável ou aplique OCR.", e);
        } catch (RuntimeException e) {
            logger.error(">>>>>> ServicoDeIndexacao - erro ao indexar o documento.", e);
            throw e;
        }
    }

    private List<Embedding> gerarEmbeddings(List<TextSegment> segments) {
        List<Embedding> embeddings = new ArrayList<>(segments.size());
        for (int inicio = 0; inicio < segments.size(); inicio += EMBEDDING_BATCH_SIZE) {
            int fim = Math.min(inicio + EMBEDDING_BATCH_SIZE, segments.size());
            List<TextSegment> lote = segments.subList(inicio, fim);
            try {
                List<Embedding> embeddingsDoLote = embeddingModel.embedAll(lote).content();
                if (embeddingsDoLote.size() != lote.size()) {
                    throw new IllegalStateException(
                            "O modelo retornou " + embeddingsDoLote.size()
                                    + " embeddings para " + lote.size() + " chunks.");
                }
                embeddings.addAll(embeddingsDoLote);
            } catch (RuntimeException e) {
                throw new IllegalStateException(
                        "Falha ao gerar embeddings para os chunks " + (inicio + 1) + "-" + fim
                                + " de " + segments.size() + ".",
                        e);
            }
        }
        return embeddings;
    }
}