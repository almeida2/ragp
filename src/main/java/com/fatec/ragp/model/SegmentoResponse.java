package com.fatec.ragp.model;
// SegmentoResponse.java
import java.util.Map;

public record SegmentoResponse(String texto, Map<String, Object> metadata) {}