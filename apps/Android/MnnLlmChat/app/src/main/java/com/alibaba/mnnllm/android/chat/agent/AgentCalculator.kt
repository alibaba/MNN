package com.alibaba.mnnllm.android.chat.agent

import java.math.*
import java.util.Locale
import kotlin.math.*

object AgentCalculator {
    const val MAX_LENGTH = 512
    private const val MAX_DEPTH = 32
    private val replacements = listOf("\\times" to "*", "\\cdot" to "*", "\\div" to "/", "\\left" to "", "\\right" to "",
        "\\(" to "", "\\)" to "", "\\*" to "*", "×" to "*", "✕" to "*", "÷" to "/", "（" to "(", "）" to ")", "−" to "-", "－" to "-", "＋" to "+", "**" to "^", "π" to "pi")

    fun evaluate(expression: String): Double {
        require(expression.length in 1..MAX_LENGTH) { "Empty or oversized expression" }
        val norm = normalize(expression)
        require(norm.length in 1..MAX_LENGTH) { "Invalid expression" }
        return Parser(norm).parse()
    }

    fun normalize(expression: String): String {
        var text = replacements.fold(expression) { acc, (f, t) -> acc.replace(f, t) }
        // Android ICU requires escaping literal '}' in regex.
        text = text.replace(Regex("\\\\frac\\{([^{}]*)\\}\\{([^{}]*)\\}"), "(($1)/($2))")
            .replace(Regex("(?<=\\d),(?=\\d{3}\\b)"), "").trim()
        return if (text.endsWith("=")) text.dropLast(1).trim() else text
    }

    fun format(value: Double): String {
        require(value.isFinite()) { "Non-finite result" }
        return if (value == 0.0) "0" else BigDecimal.valueOf(value).round(MathContext(15, RoundingMode.HALF_UP)).stripTrailingZeros().toPlainString()
    }

    fun observation(expression: String): String = try {
        "[CALC_RESULT]\nexpression: ${normalize(expression)}\nresult: ${format(evaluate(expression))}"
    } catch (e: IllegalArgumentException) { "[CALC_ERROR] ${e.message ?: "Invalid arithmetic"}. Use plain arithmetic only." }

    fun correctArithmetic(text: String) = text
    fun repairArithmeticAnswers(text: String) = text

    private class Parser(private val text: String) {
        private var index = 0; private var depth = 0
        fun parse(): Double = finite(expression().also { require(peek() == null) { "Unexpected token" } })
        private fun finite(v: Double) = v.also { require(it.isFinite()) { "Non-finite result or division by zero" } }
        private fun peek(): Char? { while (index < text.length && text[index].isWhitespace()) index++; return text.getOrNull(index) }
        private fun nested(block: () -> Double): Double {
            require(++depth <= MAX_DEPTH) { "Expression too deeply nested" }
            return try { block() } finally { depth-- }
        }
        private fun expression(): Double {
            var v = term()
            while (peek() == '+' || peek() == '-') { val op = text[index++]; val r = term(); v = finite(if (op == '+') v + r else v - r) }
            return v
        }
        private fun term(): Double {
            var v = unary()
            while (peek() in listOf('*', '/', '%')) {
                val op = text[index++]; val r = unary()
                v = finite(when (op) { '*' -> v * r; '/' -> v / r; else -> v % r })
            }
            return v
        }
        private fun power(): Double = nested { val b = primary(); if (peek() == '^') { index++; finite(b.pow(unary())) } else b }
        private fun unary(): Double = nested { when (peek()) { '-' -> { index++; -unary() }; '+' -> { index++; unary() }; else -> power() } }

        private fun primary(): Double {
            val ch = peek() ?: throw IllegalArgumentException("Expression ends too early")
            if (ch == '(') {
                index++; val v = nested { expression() }; require(peek() == ')') { "Missing closing parenthesis" }; index++
                return percent(v)
            }
            if (ch in '0'..'9' || ch == '.') {
                val start = index
                while (index < text.length && (text[index] in '0'..'9' || text[index] == '.')) index++
                if (text.getOrNull(index) in listOf('e', 'E') && text.getOrNull(index + 1)?.let { it in '0'..'9' || it in "+-" } == true) {
                    index++; if (text.getOrNull(index) in listOf('+', '-')) index++
                    while (index < text.length && text[index] in '0'..'9') index++
                }
                return percent(finite(text.substring(start, index).toDoubleOrNull() ?: throw IllegalArgumentException("Invalid number")))
            }
            if (ch in 'a'..'z' || ch in 'A'..'Z') {
                val start = index; while (index < text.length && text[index].isLetter()) index++
                val name = text.substring(start, index).lowercase(Locale.ROOT)
                if (name == "pi") return percent(Math.PI); if (name == "e") return percent(Math.E)
                require(name in setOf("sqrt", "abs", "round", "floor", "ceil", "ln", "log")) { "Unknown function" }
                require(peek() == '(') { "Missing function argument" }; index++
                val a = nested { expression() }; require(peek() == ')') { "Missing closing parenthesis" }; index++
                val v = when (name) {
                    "sqrt" -> sqrt(a); "abs" -> abs(a); "round" -> if (a >= 0) floor(a + 0.5) else ceil(a - 0.5)
                    "floor" -> floor(a); "ceil" -> ceil(a); "ln" -> ln(a); else -> log10(a)
                }
                return percent(finite(v))
            }
            throw IllegalArgumentException("Unexpected token")
        }

        private fun percent(value: Double): Double {
            if (peek() != '%') return value
            var look = index + 1; while (look < text.length && text[look].isWhitespace()) look++
            val next = text.getOrNull(look)
            if (next != null && (next in '0'..'9' || next == '(' || next == '.' || next.isLetter())) return value
            index++; return value / 100
        }
    }
}
