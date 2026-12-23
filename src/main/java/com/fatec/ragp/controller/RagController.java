package com.fatec.ragp.controller;

import java.io.IOException;

import org.springframework.http.ResponseEntity;
import org.springframework.web.multipart.MultipartFile;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;


import org.springframework.web.bind.annotation.*;
import com.fatec.ragp.service.ServicoDeIndexacao;
import com.fatec.ragp.service.ServicoDeRecuperacao;
import com.fatec.ragp.model.PerguntaRequest;
import com.fatec.ragp.model.SegmentoResponse;
import dev.langchain4j.data.segment.TextSegment;
import java.util.List;

/**
 * O processo de RAG é dividido em três etapas: INDEXAÇÃO, RECUPERAÇÃO e GERAÇÃO.
 * Na fase de INDEXAÇÃO, documentos são processados e armazenados em um índice para facilitar a recuperação futura.
 * A indexação envolve a extração de informações relevantes dos documentos, como texto, metadados e outros elementos que possam ser úteis para responder a perguntas.
 * A fase de RECUPERAÇÃO envolve a busca de informações relevantes no índice com base em a pergunta do usuário.
 * Finalmente, na fase de GERAÇÃO, uma resposta é formulada com base nas informações
 */
@CrossOrigin(origins = "*")
@RestController
@RequestMapping("/api/rag")
public class RagController {
    private final ServicoDeIndexacao indexacao;
    private final ServicoDeRecuperacao servicoDeRecuperacao;
    private final Logger logger = LogManager.getLogger(this.getClass());
    public RagController(ServicoDeIndexacao indexacao, ServicoDeRecuperacao servicoDeRecuperacao) {
        this.indexacao = indexacao;
        this.servicoDeRecuperacao = servicoDeRecuperacao;
    }

    @PostMapping("/upload")
    public ResponseEntity<String> uploadDocument(@RequestParam("file") MultipartFile file) {
        if (file.isEmpty()) {
            return ResponseEntity.badRequest().body("Por favor, selecione um arquivo.");
        }

        try {
            indexacao.ingestDocument(file.getInputStream());
            return ResponseEntity.ok("Documento indexado com sucesso: " + file.getOriginalFilename());
        } catch (IOException e) {
            return ResponseEntity.internalServerError()
                    .body("Erro ao processar o arquivo para indexação: " + e.getMessage());
        } catch (RuntimeException e) {
            return ResponseEntity.internalServerError()
                    .body("Erro ao indexar o documento: " + e.getMessage());
        }
    }
    @PostMapping("/consulta")
    public ResponseEntity<List<SegmentoResponse>> consultaDocument(@RequestBody PerguntaRequest request) {
        logger.info(">>>>>> RagController - Recebida requisição de consulta.");

        if (request == null || request.pergunta() == null || request.pergunta().isBlank()) {
            return ResponseEntity.badRequest().build();
        }

        List<TextSegment> segmentos = servicoDeRecuperacao.recuperarSegmentos(request.pergunta());

        List<SegmentoResponse> resposta = segmentos.stream()
                .map(seg -> new SegmentoResponse(seg.text(), seg.metadata().toMap()))
                .toList();

        return ResponseEntity.ok(resposta);
    }
}
