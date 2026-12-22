package com.fatec.ragp.service;

import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.Metadata;
import org.springframework.stereotype.Component;
import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.text.Normalizer;
import java.util.regex.Pattern;
/**
 * Responsável por limpar e normalizar o conteúdo textual extraído dos documentos antes de serem indexados.
 * Eliminar cabeçalhos, rodapés, números de página, marcas d'água, menus de navegação (em páginas HTML) 
 * e avisos legais repetitivos que aparecem em todas as páginas.
 */
@Component
public class LimpezaDoDocumento {
    private final Logger logger = LogManager.getLogger(this.getClass());
    // Regex pré-compilados para performance
    private static final Pattern MULTIPLOS_ESPACOS = Pattern.compile("[ \\t\\x0B\\f\\r]+");
    private static final Pattern MULTIPLAS_QUEBRAS = Pattern.compile("\\n{3,}");
    private static final Pattern HIFEN_QUEBRA_LINHA = Pattern.compile("(\\p{L})-\\s*\\n\\s*(\\p{L})");
    private static final Pattern CARACTERES_CONTROLE = Pattern.compile("[\\p{Cntrl}&&[^\\r\\n\\t]]");
    private static final Pattern NUMERO_PAGINA_ISOLADO = Pattern.compile("(?m)^\\s*(?:P[áa]gina|Page)?\\s*\\d+\\s*(?:de|of|/)\\s*\\d+\\s*(?:\\R|$)", Pattern.CASE_INSENSITIVE);
    private static final Pattern CPF_REGEX = Pattern.compile("\\b\\d{3}\\.\\d{3}\\.\\d{3}-\\d{2}\\b");
    private static final Pattern EMAIL_REGEX = Pattern.compile("\\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}\\b");

    public Document clean(Document rawDocument) {
        if (rawDocument == null || rawDocument.text() == null || rawDocument.text().isBlank()) {
            throw new IllegalArgumentException("Documento vazio ou nulo após extração.");
        }
        logger.info(">>>>>> Limpeza de Documento - Iniciando...");

        String text = rawDocument.text();

        // 1. Normalização Unicode (evita problemas de acentuação quebrada)
        text = Normalizer.normalize(text, Normalizer.Form.NFC);

        // 2. Remove caracteres de controle invisíveis (comuns em PDFs corrompidos/OCR)
        text = CARACTERES_CONTROLE.matcher(text).replaceAll("");

        // 3. Reconstroi palavras hifenizadas na quebra de linha (ex: "imple-\nmentação" -> "implementação")
        text = HIFEN_QUEBRA_LINHA.matcher(text).replaceAll("$1$2");

        // 4. Remove numeração de página isolada (ex: "Página 3 de 10", "3 / 10")
        text = NUMERO_PAGINA_ISOLADO.matcher(text).replaceAll("");

        // 5. Mascaramento básico de PII (LGPD) antes de indexar no banco vetorial
        text = CPF_REGEX.matcher(text).replaceAll("[CPF_OMITIDO]");
        text = EMAIL_REGEX.matcher(text).replaceAll("[EMAIL_OMITIDO]");

        // 6. Normalização de espaços e quebras de linha (mantendo parágrafos)
        text = text.replace("\r\n", "\n").replace("\r", "\n");
        text = MULTIPLOS_ESPACOS.matcher(text).replaceAll(" ");
        text = MULTIPLAS_QUEBRAS.matcher(text).replaceAll("\n\n");
        text = text.trim();

        if (text.length() < 30) {
            throw new IllegalArgumentException("Documento descartado: conteúdo útil insuficiente após limpeza.");
        }

        // 7. Preserva e enriquece metadados existentes
        Metadata metadata = rawDocument.metadata().copy();
        metadata.put("char_count_raw", String.valueOf(rawDocument.text().length()));
        metadata.put("char_count_clean", String.valueOf(text.length()));

        return Document.from(text, metadata);
    }
}