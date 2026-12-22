package com.fatec.ragp.controller;

import com.fatec.ragp.service.LimpezaDoDocumento;
import dev.langchain4j.data.document.Document;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

class Req01LimpezaDoDocumentoTests {

    private LimpezaDoDocumento limpezaDoDocumento;

    @BeforeEach
    void setUp() {
        limpezaDoDocumento = new LimpezaDoDocumento();
    }

    @ParameterizedTest(name = "Cenario {index}: {0}")
    @DisplayName("Deve limpar e normalizar corretamente o texto conforme as regras de RAG")
    @MethodSource("cenariosDeLimpeza")
    void deveLimparTextoConformeRegras(String cenario, String entrada, String esperado) {
        Document resultado = limpezaDoDocumento.clean(Document.from(entrada));

        assertEquals(esperado, resultado.text(), "Falha no cenário: " + cenario);
    }

    static Stream<Arguments> cenariosDeLimpeza() {
        return Stream.of(
                Arguments.of(
                        "Normalização Unicode NFC",
                        "Texto com acentuação decomposta e\u0301 um teste va\u0301lido.",
                        "Texto com acentuação decomposta é um teste válido."),
                Arguments.of(
                        "Remoção de caracteres de controle",
                        "Texto com ruido\u0000\u0007\u001F invisivel no meio do documento.",
                        "Texto com ruido invisivel no meio do documento."),
                Arguments.of(
                        "Hifenização em quebra de linha",
                        "Esta imple-\nmentação melhora a recu-\nperação semântica.",
                        "Esta implementação melhora a recuperação semântica."),
                Arguments.of(
                        "Remoção de paginação isolada (PT)",
                        "Conteúdo útil do documento.\nPágina 3 de 10\nContinuação relevante do texto.",
                        "Conteúdo útil do documento.\nContinuação relevante do texto."),
                Arguments.of(
                        "Remoção de paginação isolada (EN)",
                        "Relevant content for RAG.\nPage 2 of 5\nMore relevant content here.",
                        "Relevant content for RAG.\nMore relevant content here."),
                Arguments.of(
                        "Mascaramento de CPF",
                        "O titular possui o CPF 123.456.789-00 cadastrado no sistema.",
                        "O titular possui o CPF [CPF_OMITIDO] cadastrado no sistema."),
                Arguments.of(
                        "Mascaramento de E-mail",
                        "Para dúvidas, envie mensagem para contato@exemplo.com.br hoje.",
                        "Para dúvidas, envie mensagem para [EMAIL_OMITIDO] hoje."),
                Arguments.of(
                        "Normalização de múltiplos espaços",
                        "Texto   com\t\tmuitos    espaços   internos na frase.",
                        "Texto com muitos espaços internos na frase."),
                Arguments.of(
                        "Normalização de múltiplas quebras",
                        "Primeiro parágrafo com conteúdo.\n\n\n\nSegundo parágrafo com conteúdo.",
                        "Primeiro parágrafo com conteúdo.\n\nSegundo parágrafo com conteúdo."),
                Arguments.of(
                        "Remoção de espaços nas bordas",
                        "    Conteúdo útil cercado por espaços em branco.    ",
                        "Conteúdo útil cercado por espaços em branco.")
        );
    }

    @ParameterizedTest(name = "Entrada invalida: \"{0}\"")
    @DisplayName("Deve lançar exceção para textos nulos, vazios ou apenas com espaços")
    @MethodSource("entradasInvalidas")
    void deveRejeitarTextoNuloOuVazio(String entradaInvalida) {
        Document document = mock(Document.class);
        when(document.text()).thenReturn(entradaInvalida);

        assertThrows(IllegalArgumentException.class,
                () -> limpezaDoDocumento.clean(document));
    }

    static Stream<String> entradasInvalidas() {
        return Stream.of(null, "", "   ", "\t\n  ");
    }

    @ParameterizedTest(name = "Conteúdo insuficiente: \"{0}\"")
    @DisplayName("Deve descartar documento com menos de 30 caracteres úteis após limpeza")
    @MethodSource("conteudosInsuficientes")
    void deveDescartarDocumentoComPoucoConteudoUtil(String entradaCurta) {
        assertThrows(IllegalArgumentException.class,
                () -> limpezaDoDocumento.clean(Document.from(entradaCurta)));
    }

    static Stream<String> conteudosInsuficientes() {
        return Stream.of(
                "Texto curto",
                "Página 1 de 2",
                "   123.456.789-00   ");
    }
}
