package com.fatec.ragp.controller;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;

import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.server.LocalServerPort;

import org.springframework.core.io.FileSystemResource;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;

import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClient;

/**
 * Objetivo - Testes de integracao de componentes nao IA. Verificar se o endpoint de upload de arquivos está funcionando corretamente.
 * Simula um cliente real acessando o endpoint de upload de arquivos (similar ao POSTMAN), verificando se o arquivo é indexado com sucesso. O RestClient 
 * permite exercitar o consumo real de HTTP no código da aplicação: monta requests (get(), post(), etc.), 
 * aplica ClientHttpRequestFactory, headers padrão, cookies e conversores de mensagem.
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Req01UploadDeArquivosTests {

    @LocalServerPort
    private int port;
    /**
     * Objetivo - Testar o endpoint de upload de arquivos, simulando um cliente real (similar ao POSTMAN), verificando se um arquivo do tipo texto é indexado com sucesso.
     */

    @Test
    void ct01_upload_de_arquivo_texto_com_sucesso() {
        Path arquivo = Path.of(System.getProperty("arquivo", "F:\\data_set\\rag\\teste_de_softwarepag1.txt"));
        assertTrue(Files.isRegularFile(arquivo), () -> "Arquivo não encontrado: " + arquivo.toAbsolutePath());

        RestClient restClient = RestClient.create("http://localhost:" + port);

        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", new FileSystemResource(arquivo));

        ResponseEntity<String> response = restClient.post()
                .uri("/api/rag/upload")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(body)
                .retrieve()
                .toEntity(String.class);

        assertEquals(HttpStatus.OK, response.getStatusCode());
        assertEquals(
                "Documento indexado com sucesso: " + arquivo.getFileName(),
                response.getBody()
        );
    }
     /**
     * Objetivo - Testar o endpoint de upload de arquivos, simulando um cliente real (similar ao POSTMAN), verificando se um arquivo do tipo PDF é indexado com sucesso.
     */
    @Test
    void ct02_upload_de_arquivo_pdf_com_sucesso() {
        Path arquivo = Path.of(System.getProperty("arquivo", "F:\\data_set\\rag\\teste_de_softwarepag1.pdf"));
        assertTrue(Files.isRegularFile(arquivo), () -> "Arquivo não encontrado: " + arquivo.toAbsolutePath());

        RestClient restClient = RestClient.create("http://localhost:" + port);

        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", new FileSystemResource(arquivo));

        ResponseEntity<String> response = restClient.post()
                .uri("/api/rag/upload")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(body)
                .retrieve()
                .toEntity(String.class);

        assertEquals(HttpStatus.OK, response.getStatusCode());
        assertEquals(
                "Documento indexado com sucesso: " + arquivo.getFileName(),
                response.getBody()
        );
    }
}
