#include "mosaic_ode/rhs_ast.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace mosaic_ode::ast {
namespace {

/* --- Dual64 exact forward-mode helpers (mirror CUDA prologue bit-for-bit) --- */

inline Dual64 dual_neg(Dual64 a) noexcept {
    return {-a.val, -a.dot};
}

inline Dual64 dual_add(Dual64 a, Dual64 b) noexcept {
    return {a.val + b.val, a.dot + b.dot};
}

inline Dual64 dual_sub(Dual64 a, Dual64 b) noexcept {
    return {a.val - b.val, a.dot - b.dot};
}

inline Dual64 dual_mul(Dual64 a, Dual64 b) noexcept {
    return {a.val * b.val, a.dot * b.val + a.val * b.dot};
}

inline Dual64 dual_div(Dual64 a, Dual64 b) noexcept {
    const double q = a.val / b.val;
    return {q, (a.dot - q * b.dot) / b.val};
}

inline Dual64 dual_pow(Dual64 a, Dual64 b) noexcept {
    const double v = std::pow(a.val, b.val);
    if (std::isnan(a.val) || std::isnan(b.val) || std::isnan(a.dot) || std::isnan(b.dot)) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        return {qnan, qnan};
    }
    if (a.dot == 0.0 && b.dot == 0.0) {
        return {v, 0.0};
    }
    if (b.dot == 0.0) {
        if (b.val == 0.0) return {v, 0.0};
        if (b.val == 1.0) return {v, a.dot};
        if (b.val == 2.0) return {v, 2.0 * a.val * a.dot};
        if (b.val == 3.0) return {v, 3.0 * a.val * a.val * a.dot};
        return {v, b.val * std::pow(a.val, b.val - 1.0) * a.dot};
    }
    if (a.val > 0.0) {
        return {v, v * (b.dot * std::log(a.val) + b.val * (a.dot / a.val))};
    }
    return {v, std::numeric_limits<double>::quiet_NaN()};
}

inline Dual64 dual_sin(Dual64 a) noexcept {
    return {std::sin(a.val), std::cos(a.val) * a.dot};
}

inline Dual64 dual_cos(Dual64 a) noexcept {
    return {std::cos(a.val), -std::sin(a.val) * a.dot};
}

inline Dual64 dual_tan(Dual64 a) noexcept {
    const double c = std::cos(a.val);
    return {std::tan(a.val), (a.dot / c) / c};
}

inline Dual64 dual_exp(Dual64 a) noexcept {
    const double e = std::exp(a.val);
    return {e, e * a.dot};
}

inline Dual64 dual_log(Dual64 a) noexcept {
    return {std::log(a.val), a.dot / a.val};
}

inline Dual64 dual_sqrt(Dual64 a) noexcept {
    const double s = std::sqrt(a.val);
    return {s, a.dot / (2.0 * s)};
}

inline Dual64 dual_tanh(Dual64 a) noexcept {
    const double th = std::tanh(a.val);
    return {th, (1.0 - th * th) * a.dot};
}

inline Dual64 dual_sinh(Dual64 a) noexcept {
    return {std::sinh(a.val), std::cosh(a.val) * a.dot};
}

inline Dual64 dual_cosh(Dual64 a) noexcept {
    return {std::cosh(a.val), std::sinh(a.val) * a.dot};
}

inline Dual64 dual_abs(Dual64 a) noexcept {
    if (std::isnan(a.val) || std::isnan(a.dot)) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        return {qnan, qnan};
    }
    const double s = (a.val > 0.0) ? 1.0 : ((a.val < 0.0) ? -1.0 : 0.0);
    return {std::fabs(a.val), s * a.dot};
}

inline Dual64 dual_min(Dual64 a, Dual64 b) noexcept {
    if (std::isnan(a.val) || std::isnan(b.val) || std::isnan(a.dot) || std::isnan(b.dot)) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        return {qnan, qnan};
    }
    return (a.val <= b.val) ? a : b;
}

inline Dual64 dual_max(Dual64 a, Dual64 b) noexcept {
    if (std::isnan(a.val) || std::isnan(b.val) || std::isnan(a.dot) || std::isnan(b.dot)) {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        return {qnan, qnan};
    }
    return (a.val >= b.val) ? a : b;
}

inline double eval_min_scalar(double a, double b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return (a <= b) ? a : b;
}

inline double eval_max_scalar(double a, double b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<double>::quiet_NaN();
    return (a >= b) ? a : b;
}

/* --- Strict lexer --- */

enum class TokenKind : std::uint8_t {
    Number = 0,
    Ident,
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    End
};

struct Token {
    TokenKind kind{TokenKind::End};
    std::string_view text{};
    double number{0.0};
    std::size_t pos{0u};
};

inline bool is_ascii_digit(unsigned char c) noexcept {
    return c >= '0' && c <= '9';
}

inline bool is_ident_start(unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool is_ident_char(unsigned char c) noexcept {
    return is_ident_start(c) || is_ascii_digit(c);
}

inline bool is_space(unsigned char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool parse_strict_index(std::string_view text, std::size_t max_exclusive, std::size_t &out, std::string &err) {
    if (text.empty()) {
        err = "empty index literal";
        return false;
    }
    if (text.size() > 1u && text[0] == '0') {
        err = "leading zero in index literal is rejected";
        return false;
    }
    std::size_t val = 0u;
    for (char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        if (!is_ascii_digit(c)) {
            err = "non-digit character in index literal";
            return false;
        }
        const std::size_t d = static_cast<std::size_t>(c - '0');
        if (val > (std::numeric_limits<std::size_t>::max() - d) / 10u) {
            err = "index literal overflow";
            return false;
        }
        val = val * 10u + d;
    }
    if (val >= max_exclusive) {
        err = "index out of bounds";
        return false;
    }
    out = val;
    return true;
}

bool tokenize(
    std::string_view src,
    std::size_t max_tokens,
    std::vector<Token> &tokens,
    std::string &err) {
    tokens.clear();
    if (src.empty()) {
        err = "empty expression";
        return false;
    }
    if (src.size() > kMaxExpressionBytes) {
        err = "expression exceeds maximum byte length";
        return false;
    }

    /* Fail-closed raw byte & forbidden sequence pre-scan. */
    for (std::size_t i = 0; i < src.size(); ++i) {
        const auto c = static_cast<unsigned char>(src[i]);
        if (c == '\0') {
            err = "embedded NUL byte rejected";
            return false;
        }
        if (is_space(c)) continue;
        if (c < 0x20u || c >= 0x7Fu) {
            err = "non-ASCII or control character rejected";
            return false;
        }
        switch (c) {
        case ';': case '#': case '{': case '}': case '\\': case '"': case '\'':
        case '$': case '@': case '`': case '?': case ':': case '&': case '|':
        case '!': case '~': case '%': case '=': case '<': case '>':
            err = "forbidden character in expression";
            return false;
        default:
            break;
        }
        if (i + 1u < src.size()) {
            const auto n = static_cast<unsigned char>(src[i + 1u]);
            if ((c == '-' && n == '>') || (c == ':' && n == ':') ||
                (c == '/' && (n == '*' || n == '/'))) {
                err = "forbidden C/C++ token sequence in expression";
                return false;
            }
        }
    }

    std::size_t i = 0u;
    while (i < src.size()) {
        const auto c = static_cast<unsigned char>(src[i]);
        if (is_space(c)) {
            ++i;
            continue;
        }
        if (tokens.size() >= max_tokens) {
            err = "expression exceeds max_ast_tokens";
            return false;
        }

        if (is_ascii_digit(c) || c == '.') {
            const std::size_t start = i;
            bool saw_digit = false;
            while (i < src.size() && is_ascii_digit(static_cast<unsigned char>(src[i]))) {
                saw_digit = true;
                ++i;
            }
            if (i < src.size() && src[i] == '.') {
                ++i;
                while (i < src.size() && is_ascii_digit(static_cast<unsigned char>(src[i]))) {
                    saw_digit = true;
                    ++i;
                }
            }
            if (!saw_digit) {
                err = "malformed numeric literal";
                return false;
            }
            if (i < src.size() && (src[i] == 'e' || src[i] == 'E')) {
                ++i;
                if (i < src.size() && (src[i] == '+' || src[i] == '-')) ++i;
                const std::size_t exp_start = i;
                while (i < src.size() && is_ascii_digit(static_cast<unsigned char>(src[i]))) ++i;
                if (i == exp_start) {
                    err = "malformed exponent in numeric literal";
                    return false;
                }
            }
            if (i < src.size()) {
                const auto next = static_cast<unsigned char>(src[i]);
                if (next == '.' || is_ident_start(next)) {
                    err = "malformed suffix or trailing dot on numeric literal";
                    return false;
                }
            }
            const std::string_view lit = src.substr(start, i - start);
            std::string tmp(lit);
            errno = 0;
            char *endptr = nullptr;
            const double val = std::strtod(tmp.c_str(), &endptr);
            if (endptr != tmp.c_str() + tmp.size() || !std::isfinite(val)) {
                err = "numeric literal out of finite double range";
                return false;
            }
            if (errno == ERANGE && std::fabs(val) > 1.0) {
                err = "numeric literal overflow";
                return false;
            }
            tokens.push_back(Token{TokenKind::Number, lit, val, start});
            continue;
        }

        if (is_ident_start(c)) {
            const std::size_t start = i;
            ++i;
            while (i < src.size() && is_ident_char(static_cast<unsigned char>(src[i]))) ++i;
            tokens.push_back(Token{TokenKind::Ident, src.substr(start, i - start), 0.0, start});
            continue;
        }

        TokenKind tk = TokenKind::End;
        switch (c) {
        case '+': tk = TokenKind::Plus; break;
        case '-': tk = TokenKind::Minus; break;
        case '*': tk = TokenKind::Star; break;
        case '/': tk = TokenKind::Slash; break;
        case '^': tk = TokenKind::Caret; break;
        case '(': tk = TokenKind::LParen; break;
        case ')': tk = TokenKind::RParen; break;
        case '[': tk = TokenKind::LBracket; break;
        case ']': tk = TokenKind::RBracket; break;
        case ',': tk = TokenKind::Comma; break;
        default:
            err = "unexpected character in expression";
            return false;
        }
        tokens.push_back(Token{tk, src.substr(i, 1u), 0.0, i});
        ++i;
    }

    if (tokens.empty()) {
        err = "expression contains no tokens";
        return false;
    }
    tokens.push_back(Token{TokenKind::End, {}, 0.0, src.size()});
    return true;
}

/* --- Recursive-descent parser --- */

class Parser {
public:
    Parser(
        const std::vector<Token> &tokens,
        DomainMode mode,
        StencilBoundary lap1d_bc,
        std::size_t num_components,
        std::size_t num_params,
        std::size_t max_depth,
        std::vector<AstNode> &nodes,
        std::string &err)
        : tokens_(tokens),
          mode_(mode),
          lap1d_bc_(lap1d_bc),
          num_components_(num_components),
          num_params_(num_params),
          max_depth_(max_depth),
          nodes_(nodes),
          err_(err) {}

    bool parse_root(std::uint32_t &out_root, std::size_t &out_max_depth) {
        std::size_t depth = 0u;
        if (!parse_expr(out_root, depth)) return false;
        if (peek().kind != TokenKind::End) {
            err_ = "unexpected trailing token";
            return false;
        }
        out_max_depth = max_depth_seen_;
        return true;
    }

private:
    const Token &peek() const noexcept { return tokens_[pos_]; }
    const Token &consume() noexcept { return tokens_[pos_++]; }

    bool enter_depth(std::size_t &saved_depth) {
        saved_depth = cur_depth_;
        ++cur_depth_;
        if (cur_depth_ > max_depth_) {
            err_ = "expression exceeds max_ast_depth";
            return false;
        }
        if (cur_depth_ > max_depth_seen_) {
            max_depth_seen_ = cur_depth_;
        }
        return true;
    }

    void leave_depth(std::size_t saved_depth) noexcept {
        cur_depth_ = saved_depth;
    }

    bool push_node(const AstNode &n, std::uint32_t &out_id) {
        if (nodes_.size() >= kMaxTotalAstNodes) {
            err_ = "program exceeds maximum total AST nodes";
            return false;
        }
        out_id = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back(n);
        return true;
    }

    bool parse_expr(std::uint32_t &out_id, std::size_t &out_height) {
        std::size_t saved = 0u;
        if (!enter_depth(saved)) return false;
        std::uint32_t left = 0u;
        std::size_t left_h = 0u;
        if (!parse_term(left, left_h)) return false;
        while (peek().kind == TokenKind::Plus || peek().kind == TokenKind::Minus) {
            const TokenKind op = consume().kind;
            std::uint32_t right = 0u;
            std::size_t right_h = 0u;
            if (!parse_term(right, right_h)) return false;
            const std::size_t h = std::max(left_h, right_h) + 1u;
            if (h > max_depth_) {
                err_ = "AST depth exceeds max_ast_depth";
                return false;
            }
            if (h > max_depth_seen_) max_depth_seen_ = h;
            AstNode node{};
            node.kind = (op == TokenKind::Plus) ? NodeKind::Add : NodeKind::Sub;
            node.lhs = left;
            node.rhs = right;
            if (!push_node(node, left)) return false;
            left_h = h;
        }
        leave_depth(saved);
        out_id = left;
        out_height = left_h;
        return true;
    }

    bool parse_term(std::uint32_t &out_id, std::size_t &out_height) {
        std::size_t saved = 0u;
        if (!enter_depth(saved)) return false;
        std::uint32_t left = 0u;
        std::size_t left_h = 0u;
        if (!parse_unary(left, left_h)) return false;
        while (peek().kind == TokenKind::Star || peek().kind == TokenKind::Slash) {
            const TokenKind op = consume().kind;
            std::uint32_t right = 0u;
            std::size_t right_h = 0u;
            if (!parse_unary(right, right_h)) return false;
            const std::size_t h = std::max(left_h, right_h) + 1u;
            if (h > max_depth_) {
                err_ = "AST depth exceeds max_ast_depth";
                return false;
            }
            if (h > max_depth_seen_) max_depth_seen_ = h;
            AstNode node{};
            node.kind = (op == TokenKind::Star) ? NodeKind::Mul : NodeKind::Div;
            node.lhs = left;
            node.rhs = right;
            if (!push_node(node, left)) return false;
            left_h = h;
        }
        leave_depth(saved);
        out_id = left;
        out_height = left_h;
        return true;
    }

    bool parse_unary(std::uint32_t &out_id, std::size_t &out_height) {
        if (peek().kind == TokenKind::Plus || peek().kind == TokenKind::Minus) {
            std::size_t saved = 0u;
            if (!enter_depth(saved)) return false;
            const TokenKind op = consume().kind;
            std::uint32_t sub = 0u;
            std::size_t sub_h = 0u;
            if (!parse_unary(sub, sub_h)) return false;
            if (op == TokenKind::Minus) {
                const std::size_t h = sub_h + 1u;
                if (h > max_depth_) {
                    err_ = "AST depth exceeds max_ast_depth";
                    return false;
                }
                if (h > max_depth_seen_) max_depth_seen_ = h;
                AstNode node{};
                node.kind = NodeKind::Neg;
                node.lhs = sub;
                if (!push_node(node, out_id)) return false;
                out_height = h;
            } else {
                out_id = sub;
                out_height = sub_h;
            }
            leave_depth(saved);
            return true;
        }
        return parse_power(out_id, out_height);
    }

    bool parse_power(std::uint32_t &out_id, std::size_t &out_height) {
        std::size_t saved = 0u;
        if (!enter_depth(saved)) return false;
        std::uint32_t base = 0u;
        std::size_t base_h = 0u;
        if (!parse_primary(base, base_h)) return false;
        if (peek().kind == TokenKind::Caret) {
            consume();
            std::uint32_t exp_node = 0u;
            std::size_t exp_h = 0u;
            if (!parse_unary(exp_node, exp_h)) return false;
            const std::size_t h = std::max(base_h, exp_h) + 1u;
            if (h > max_depth_) {
                err_ = "AST depth exceeds max_ast_depth";
                return false;
            }
            if (h > max_depth_seen_) max_depth_seen_ = h;
            AstNode node{};
            node.kind = NodeKind::Pow;
            node.lhs = base;
            node.rhs = exp_node;
            if (!push_node(node, out_id)) return false;
            out_height = h;
        } else {
            out_id = base;
            out_height = base_h;
        }
        leave_depth(saved);
        return true;
    }

    bool parse_bracket_index(std::size_t max_exclusive, std::size_t &out_idx) {
        if (consume().kind != TokenKind::LBracket) {
            err_ = "expected '['";
            return false;
        }
        if (peek().kind != TokenKind::Number) {
            err_ = "expected non-negative integer index inside '[]'";
            return false;
        }
        const Token num_tok = consume();
        if (!parse_strict_index(num_tok.text, max_exclusive, out_idx, err_)) {
            return false;
        }
        if (consume().kind != TokenKind::RBracket) {
            err_ = "expected ']'";
            return false;
        }
        return true;
    }

    bool parse_stencil_call(NodeKind kind, std::uint32_t &out_id, std::size_t &out_height) {
        if (consume().kind != TokenKind::LParen) {
            err_ = "expected '(' after stencil operator";
            return false;
        }
        if (peek().kind != TokenKind::Number) {
            err_ = "stencil operator requires a literal component index";
            return false;
        }
        const Token num_tok = consume();
        std::size_t comp = 0u;
        if (!parse_strict_index(num_tok.text, num_components_, comp, err_)) {
            return false;
        }
        if (consume().kind != TokenKind::RParen) {
            err_ = "expected ')' after stencil component index";
            return false;
        }
        AstNode node{};
        node.kind = kind;
        node.index = static_cast<std::uint32_t>(comp);
        if (!push_node(node, out_id)) return false;
        out_height = 1u;
        return true;
    }

    bool parse_math_call(NodeKind kind, int arity, std::uint32_t &out_id, std::size_t &out_height) {
        if (consume().kind != TokenKind::LParen) {
            err_ = "expected '(' after function name";
            return false;
        }
        std::uint32_t a = 0u;
        std::size_t ah = 0u;
        if (!parse_expr(a, ah)) return false;
        std::uint32_t b = 0u;
        std::size_t bh = 0u;
        if (arity == 2) {
            if (consume().kind != TokenKind::Comma) {
                err_ = "expected ',' in two-argument function call";
                return false;
            }
            if (!parse_expr(b, bh)) return false;
        }
        if (consume().kind != TokenKind::RParen) {
            err_ = "expected ')' closing function call";
            return false;
        }
        const std::size_t h = (arity == 2 ? std::max(ah, bh) : ah) + 1u;
        if (h > max_depth_) {
            err_ = "AST depth exceeds max_ast_depth";
            return false;
        }
        if (h > max_depth_seen_) max_depth_seen_ = h;
        AstNode node{};
        node.kind = kind;
        node.lhs = a;
        node.rhs = b;
        if (!push_node(node, out_id)) return false;
        out_height = h;
        return true;
    }

    bool parse_primary(std::uint32_t &out_id, std::size_t &out_height) {
        const Token tok = peek();
        if (tok.kind == TokenKind::Number) {
            consume();
            AstNode node{};
            node.kind = NodeKind::Literal;
            node.literal = tok.number;
            if (!push_node(node, out_id)) return false;
            out_height = 1u;
            return true;
        }

        if (tok.kind == TokenKind::LParen) {
            std::size_t saved = 0u;
            if (!enter_depth(saved)) return false;
            consume();
            if (!parse_expr(out_id, out_height)) return false;
            if (consume().kind != TokenKind::RParen) {
                err_ = "unmatched '('";
                return false;
            }
            leave_depth(saved);
            return true;
        }

        if (tok.kind == TokenKind::Ident) {
            consume();
            const std::string_view name = tok.text;
            if (name == "t") {
                if (peek().kind == TokenKind::LParen || peek().kind == TokenKind::LBracket) {
                    err_ = "'t' cannot be called or indexed";
                    return false;
                }
                AstNode node{};
                node.kind = NodeKind::Time;
                if (!push_node(node, out_id)) return false;
                out_height = 1u;
                return true;
            }
            if (name == "y") {
                std::size_t idx = 0u;
                if (!parse_bracket_index(num_components_, idx)) return false;
                AstNode node{};
                node.kind = NodeKind::StateRef;
                node.index = static_cast<std::uint32_t>(idx);
                if (!push_node(node, out_id)) return false;
                out_height = 1u;
                return true;
            }
            if (name == "u") {
                if (mode_ == DomainMode::Ode) {
                    err_ = "'u[c]' stencil reference is only valid in Stencil1D/Stencil2D mode";
                    return false;
                }
                std::size_t idx = 0u;
                if (!parse_bracket_index(num_components_, idx)) return false;
                AstNode node{};
                node.kind = NodeKind::StateRef;
                node.index = static_cast<std::uint32_t>(idx);
                if (!push_node(node, out_id)) return false;
                out_height = 1u;
                return true;
            }
            if (name.size() >= 3u && name[0] == 'u' && name[1] == '_') {
                if (peek().kind == TokenKind::LParen || peek().kind == TokenKind::LBracket) {
                    err_ = "state symbol 'u_i' cannot be called or indexed";
                    return false;
                }
                std::size_t idx = 0u;
                if (!parse_strict_index(name.substr(2u), num_components_, idx, err_)) return false;
                AstNode node{};
                node.kind = NodeKind::StateRef;
                node.index = static_cast<std::uint32_t>(idx);
                if (!push_node(node, out_id)) return false;
                out_height = 1u;
                return true;
            }
            if (name == "p") {
                if (num_params_ == 0u) {
                    err_ = "parameter reference p[k] rejected when num_params == 0";
                    return false;
                }
                std::size_t idx = 0u;
                if (!parse_bracket_index(num_params_, idx)) return false;
                AstNode node{};
                node.kind = NodeKind::ParamRef;
                node.index = static_cast<std::uint32_t>(idx);
                if (!push_node(node, out_id)) return false;
                out_height = 1u;
                return true;
            }

            /* Stencil intrinsics (strictly mode-gated). */
            if (name == "lap1d" || name == "lap1d_neumann" || name == "lap1d_periodic") {
                if (mode_ != DomainMode::Stencil1D) {
                    err_ = "1D stencil intrinsic rejected outside Stencil1D mode";
                    return false;
                }
                NodeKind k = NodeKind::Lap1DNeumann;
                if (name == "lap1d_periodic" ||
                    (name == "lap1d" && lap1d_bc_ == StencilBoundary::Periodic)) {
                    k = NodeKind::Lap1DPeriodic;
                }
                return parse_stencil_call(k, out_id, out_height);
            }
            if (name == "lap2d_neumann" || name == "lap2d_periodic") {
                if (mode_ != DomainMode::Stencil2D) {
                    err_ = "2D stencil intrinsic rejected outside Stencil2D mode";
                    return false;
                }
                const NodeKind k = (name == "lap2d_periodic") ? NodeKind::Lap2DPeriodic
                                                              : NodeKind::Lap2DNeumann;
                return parse_stencil_call(k, out_id, out_height);
            }

            /* Allowlisted math functions. */
            if (name == "sin") return parse_math_call(NodeKind::Sin, 1, out_id, out_height);
            if (name == "cos") return parse_math_call(NodeKind::Cos, 1, out_id, out_height);
            if (name == "tan") return parse_math_call(NodeKind::Tan, 1, out_id, out_height);
            if (name == "exp") return parse_math_call(NodeKind::Exp, 1, out_id, out_height);
            if (name == "log") return parse_math_call(NodeKind::Log, 1, out_id, out_height);
            if (name == "sqrt") return parse_math_call(NodeKind::Sqrt, 1, out_id, out_height);
            if (name == "tanh") return parse_math_call(NodeKind::Tanh, 1, out_id, out_height);
            if (name == "sinh") return parse_math_call(NodeKind::Sinh, 1, out_id, out_height);
            if (name == "cosh") return parse_math_call(NodeKind::Cosh, 1, out_id, out_height);
            if (name == "abs") return parse_math_call(NodeKind::Abs, 1, out_id, out_height);
            if (name == "pow") return parse_math_call(NodeKind::Pow, 2, out_id, out_height);
            if (name == "min") return parse_math_call(NodeKind::Min, 2, out_id, out_height);
            if (name == "max") return parse_math_call(NodeKind::Max, 2, out_id, out_height);

            err_ = "unknown identifier or disallowed function";
            return false;
        }

        err_ = "unexpected token in primary expression";
        return false;
    }

    const std::vector<Token> &tokens_;
    DomainMode mode_;
    StencilBoundary lap1d_bc_;
    std::size_t num_components_;
    std::size_t num_params_;
    std::size_t max_depth_;
    std::size_t pos_{0u};
    std::size_t cur_depth_{0u};
    std::size_t max_depth_seen_{0u};
    std::vector<AstNode> &nodes_;
    std::string &err_;
};

/* --- Canonical FNV-1a 64-bit digest over typed AST nodes --- */

inline void fnv1a_byte(std::uint64_t &h, std::uint8_t b) noexcept {
    h ^= static_cast<std::uint64_t>(b);
    h *= 1099511628211ULL;
}

template <typename T>
inline void fnv1a_pod(std::uint64_t &h, const T &val) noexcept {
    const auto *p = reinterpret_cast<const std::uint8_t *>(&val);
    for (std::size_t i = 0; i < sizeof(T); ++i) fnv1a_byte(h, p[i]);
}

std::uint64_t compute_ast_digest64(const RhsAstProgram &prog) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    fnv1a_pod(h, static_cast<std::uint8_t>(prog.domain_mode));
    fnv1a_pod(h, static_cast<std::uint8_t>(prog.lap1d_boundary));
    fnv1a_pod(h, static_cast<std::uint64_t>(prog.num_components));
    fnv1a_pod(h, static_cast<std::uint64_t>(prog.num_params));
    fnv1a_pod(h, static_cast<std::uint64_t>(prog.roots.size()));
    for (std::uint32_t r : prog.roots) fnv1a_pod(h, r);
    fnv1a_pod(h, static_cast<std::uint64_t>(prog.nodes.size()));
    for (const AstNode &n : prog.nodes) {
        fnv1a_pod(h, static_cast<std::uint8_t>(n.kind));
        fnv1a_pod(h, n.lhs);
        fnv1a_pod(h, n.rhs);
        fnv1a_pod(h, n.index);
        std::uint64_t bits = 0u;
        std::memcpy(&bits, &n.literal, sizeof(bits));
        fnv1a_pod(h, bits);
    }
    return h;
}

/* --- Canonical locale-independent IEEE-754 double formatter --- */

std::string format_double_literal(double x) {
    if (!std::isfinite(x)) {
        throw std::invalid_argument("non-finite literal in RhsAstProgram");
    }
    if (x == 0.0) {
        return std::signbit(x) ? "(-0.0)" : "0.0";
    }
    char buf[64]{};
    auto res = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::general, 17);
    if (res.ec != std::errc{}) {
        return "0.0";
    }
    std::string s(buf, static_cast<std::size_t>(res.ptr - buf));
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
        s.find('E') == std::string::npos) {
        s += ".0";
    }
    if (!s.empty() && s[0] == '-') {
        return "(" + s + ")";
    }
    return s;
}

void emit_rhs_expr(
    const RhsAstProgram &prog,
    std::uint32_t id,
    std::string &out) {
    const AstNode &n = prog.nodes[id];
    switch (n.kind) {
    case NodeKind::Literal:
        out += format_double_literal(n.literal);
        return;
    case NodeKind::Time:
        out += "t";
        return;
    case NodeKind::StateRef:
        if (prog.domain_mode == DomainMode::Ode) {
            out += "y[";
            out += std::to_string(n.index);
            out += "u]";
        } else {
            out += "y[cell_base + ";
            out += std::to_string(n.index);
            out += "u]";
        }
        return;
    case NodeKind::ParamRef:
        out += "p[";
        out += std::to_string(n.index);
        out += "u]";
        return;
    case NodeKind::Lap1DNeumann:
        out += "mosaic_ast_lap1d_neumann(y, i, nx, nc, ";
        out += std::to_string(n.index);
        out += "u)";
        return;
    case NodeKind::Lap1DPeriodic:
        out += "mosaic_ast_lap1d_periodic(y, i, nx, nc, ";
        out += std::to_string(n.index);
        out += "u)";
        return;
    case NodeKind::Lap2DNeumann:
        out += "mosaic_ast_lap2d_neumann(y, i, j, nx, ny, nc, ";
        out += std::to_string(n.index);
        out += "u)";
        return;
    case NodeKind::Lap2DPeriodic:
        out += "mosaic_ast_lap2d_periodic(y, i, j, nx, ny, nc, ";
        out += std::to_string(n.index);
        out += "u)";
        return;
    case NodeKind::Neg:
        out += "(-(";
        emit_rhs_expr(prog, n.lhs, out);
        out += "))";
        return;
    case NodeKind::Add:
        out += "("; emit_rhs_expr(prog, n.lhs, out); out += " + "; emit_rhs_expr(prog, n.rhs, out); out += ")";
        return;
    case NodeKind::Sub:
        out += "("; emit_rhs_expr(prog, n.lhs, out); out += " - "; emit_rhs_expr(prog, n.rhs, out); out += ")";
        return;
    case NodeKind::Mul:
        out += "("; emit_rhs_expr(prog, n.lhs, out); out += " * "; emit_rhs_expr(prog, n.rhs, out); out += ")";
        return;
    case NodeKind::Div:
        out += "("; emit_rhs_expr(prog, n.lhs, out); out += " / "; emit_rhs_expr(prog, n.rhs, out); out += ")";
        return;
    case NodeKind::Pow:
        out += "pow("; emit_rhs_expr(prog, n.lhs, out); out += ", "; emit_rhs_expr(prog, n.rhs, out); out += ")";
        return;
    case NodeKind::Sin: out += "sin("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Cos: out += "cos("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Tan: out += "tan("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Exp: out += "exp("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Log: out += "log("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Sqrt: out += "sqrt("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Tanh: out += "tanh("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Sinh: out += "sinh("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Cosh: out += "cosh("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Abs: out += "fabs("; emit_rhs_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Min:
        out += "mosaic_ast_min("; emit_rhs_expr(prog, n.lhs, out); out += ", "; emit_rhs_expr(prog, n.rhs, out); out += ")";
        return;
    case NodeKind::Max:
        out += "mosaic_ast_max("; emit_rhs_expr(prog, n.lhs, out); out += ", "; emit_rhs_expr(prog, n.rhs, out); out += ")";
        return;
    }
}

void emit_dual_expr(
    const RhsAstProgram &prog,
    std::uint32_t id,
    std::string &out) {
    const AstNode &n = prog.nodes[id];
    switch (n.kind) {
    case NodeKind::Literal:
        out += "mosaic_d_const(";
        out += format_double_literal(n.literal);
        out += ")";
        return;
    case NodeKind::Time:
        out += "mosaic_d_const(t)";
        return;
    case NodeKind::StateRef:
        if (prog.domain_mode == DomainMode::Ode) {
            out += "mosaic_d_make(y[";
            out += std::to_string(n.index);
            out += "u], v[";
            out += std::to_string(n.index);
            out += "u])";
        } else {
            out += "mosaic_d_make(y[cell_base + ";
            out += std::to_string(n.index);
            out += "u], v[cell_base + ";
            out += std::to_string(n.index);
            out += "u])";
        }
        return;
    case NodeKind::ParamRef:
        out += "mosaic_d_const(p[";
        out += std::to_string(n.index);
        out += "u])";
        return;
    case NodeKind::Lap1DNeumann:
        out += "mosaic_d_make(mosaic_ast_lap1d_neumann(y, i, nx, nc, ";
        out += std::to_string(n.index);
        out += "u), mosaic_ast_lap1d_neumann(v, i, nx, nc, ";
        out += std::to_string(n.index);
        out += "u))";
        return;
    case NodeKind::Lap1DPeriodic:
        out += "mosaic_d_make(mosaic_ast_lap1d_periodic(y, i, nx, nc, ";
        out += std::to_string(n.index);
        out += "u), mosaic_ast_lap1d_periodic(v, i, nx, nc, ";
        out += std::to_string(n.index);
        out += "u))";
        return;
    case NodeKind::Lap2DNeumann:
        out += "mosaic_d_make(mosaic_ast_lap2d_neumann(y, i, j, nx, ny, nc, ";
        out += std::to_string(n.index);
        out += "u), mosaic_ast_lap2d_neumann(v, i, j, nx, ny, nc, ";
        out += std::to_string(n.index);
        out += "u))";
        return;
    case NodeKind::Lap2DPeriodic:
        out += "mosaic_d_make(mosaic_ast_lap2d_periodic(y, i, j, nx, ny, nc, ";
        out += std::to_string(n.index);
        out += "u), mosaic_ast_lap2d_periodic(v, i, j, nx, ny, nc, ";
        out += std::to_string(n.index);
        out += "u))";
        return;
    case NodeKind::Neg:
        out += "mosaic_d_neg("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Add:
        out += "mosaic_d_add("; emit_dual_expr(prog, n.lhs, out); out += ", "; emit_dual_expr(prog, n.rhs, out); out += ")"; return;
    case NodeKind::Sub:
        out += "mosaic_d_sub("; emit_dual_expr(prog, n.lhs, out); out += ", "; emit_dual_expr(prog, n.rhs, out); out += ")"; return;
    case NodeKind::Mul:
        out += "mosaic_d_mul("; emit_dual_expr(prog, n.lhs, out); out += ", "; emit_dual_expr(prog, n.rhs, out); out += ")"; return;
    case NodeKind::Div:
        out += "mosaic_d_div("; emit_dual_expr(prog, n.lhs, out); out += ", "; emit_dual_expr(prog, n.rhs, out); out += ")"; return;
    case NodeKind::Pow:
        out += "mosaic_d_pow("; emit_dual_expr(prog, n.lhs, out); out += ", "; emit_dual_expr(prog, n.rhs, out); out += ")"; return;
    case NodeKind::Sin: out += "mosaic_d_sin("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Cos: out += "mosaic_d_cos("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Tan: out += "mosaic_d_tan("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Exp: out += "mosaic_d_exp("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Log: out += "mosaic_d_log("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Sqrt: out += "mosaic_d_sqrt("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Tanh: out += "mosaic_d_tanh("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Sinh: out += "mosaic_d_sinh("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Cosh: out += "mosaic_d_cosh("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Abs: out += "mosaic_d_abs("; emit_dual_expr(prog, n.lhs, out); out += ")"; return;
    case NodeKind::Min:
        out += "mosaic_d_min("; emit_dual_expr(prog, n.lhs, out); out += ", "; emit_dual_expr(prog, n.rhs, out); out += ")"; return;
    case NodeKind::Max:
        out += "mosaic_d_max("; emit_dual_expr(prog, n.lhs, out); out += ", "; emit_dual_expr(prog, n.rhs, out); out += ")"; return;
    }
}

/* --- Trusted static CUDA device helpers (zero caller interpolation) --- */

constexpr const char *kCudaPrologue = R"CU(
struct MosaicDual64 {
    double val;
    double dot;
};

__device__ __forceinline__ double mosaic_qnan() {
    return __longlong_as_double(0x7ff8000000000000LL);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_const(double c) {
    MosaicDual64 r; r.val = c; r.dot = 0.0; return r;
}

__device__ __forceinline__ MosaicDual64 mosaic_d_make(double v, double d) {
    MosaicDual64 r; r.val = v; r.dot = d; return r;
}

__device__ __forceinline__ MosaicDual64 mosaic_d_neg(MosaicDual64 a) {
    return mosaic_d_make(-a.val, -a.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_add(MosaicDual64 a, MosaicDual64 b) {
    return mosaic_d_make(a.val + b.val, a.dot + b.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_sub(MosaicDual64 a, MosaicDual64 b) {
    return mosaic_d_make(a.val - b.val, a.dot - b.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_mul(MosaicDual64 a, MosaicDual64 b) {
    return mosaic_d_make(a.val * b.val, a.dot * b.val + a.val * b.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_div(MosaicDual64 a, MosaicDual64 b) {
    double q = a.val / b.val;
    return mosaic_d_make(q, (a.dot - q * b.dot) / b.val);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_pow(MosaicDual64 a, MosaicDual64 b) {
    double v = pow(a.val, b.val);
    if (isnan(a.val) || isnan(b.val) || isnan(a.dot) || isnan(b.dot)) {
        double qn = mosaic_qnan();
        return mosaic_d_make(qn, qn);
    }
    if (a.dot == 0.0 && b.dot == 0.0) {
        return mosaic_d_make(v, 0.0);
    }
    if (b.dot == 0.0) {
        if (b.val == 0.0) return mosaic_d_make(v, 0.0);
        if (b.val == 1.0) return mosaic_d_make(v, a.dot);
        if (b.val == 2.0) return mosaic_d_make(v, 2.0 * a.val * a.dot);
        if (b.val == 3.0) return mosaic_d_make(v, 3.0 * a.val * a.val * a.dot);
        return mosaic_d_make(v, b.val * pow(a.val, b.val - 1.0) * a.dot);
    }
    if (a.val > 0.0) {
        return mosaic_d_make(v, v * (b.dot * log(a.val) + b.val * (a.dot / a.val)));
    }
    return mosaic_d_make(v, mosaic_qnan());
}

__device__ __forceinline__ MosaicDual64 mosaic_d_sin(MosaicDual64 a) {
    return mosaic_d_make(sin(a.val), cos(a.val) * a.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_cos(MosaicDual64 a) {
    return mosaic_d_make(cos(a.val), -sin(a.val) * a.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_tan(MosaicDual64 a) {
    double c = cos(a.val);
    return mosaic_d_make(tan(a.val), (a.dot / c) / c);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_exp(MosaicDual64 a) {
    double e = exp(a.val);
    return mosaic_d_make(e, e * a.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_log(MosaicDual64 a) {
    return mosaic_d_make(log(a.val), a.dot / a.val);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_sqrt(MosaicDual64 a) {
    double s = sqrt(a.val);
    return mosaic_d_make(s, a.dot / (2.0 * s));
}

__device__ __forceinline__ MosaicDual64 mosaic_d_tanh(MosaicDual64 a) {
    double th = tanh(a.val);
    return mosaic_d_make(th, (1.0 - th * th) * a.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_sinh(MosaicDual64 a) {
    return mosaic_d_make(sinh(a.val), cosh(a.val) * a.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_cosh(MosaicDual64 a) {
    return mosaic_d_make(cosh(a.val), sinh(a.val) * a.dot);
}

__device__ __forceinline__ MosaicDual64 mosaic_d_abs(MosaicDual64 a) {
    if (isnan(a.val) || isnan(a.dot)) {
        double qn = mosaic_qnan();
        return mosaic_d_make(qn, qn);
    }
    double s = (a.val > 0.0) ? 1.0 : ((a.val < 0.0) ? -1.0 : 0.0);
    return mosaic_d_make(fabs(a.val), s * a.dot);
}

__device__ __forceinline__ double mosaic_ast_min(double a, double b) {
    if (isnan(a) || isnan(b)) return mosaic_qnan();
    return (a <= b) ? a : b;
}

__device__ __forceinline__ double mosaic_ast_max(double a, double b) {
    if (isnan(a) || isnan(b)) return mosaic_qnan();
    return (a >= b) ? a : b;
}

__device__ __forceinline__ MosaicDual64 mosaic_d_min(MosaicDual64 a, MosaicDual64 b) {
    if (isnan(a.val) || isnan(b.val) || isnan(a.dot) || isnan(b.dot)) {
        double qn = mosaic_qnan();
        return mosaic_d_make(qn, qn);
    }
    return (a.val <= b.val) ? a : b;
}

__device__ __forceinline__ MosaicDual64 mosaic_d_max(MosaicDual64 a, MosaicDual64 b) {
    if (isnan(a.val) || isnan(b.val) || isnan(a.dot) || isnan(b.dot)) {
        double qn = mosaic_qnan();
        return mosaic_d_make(qn, qn);
    }
    return (a.val >= b.val) ? a : b;
}

__device__ __forceinline__ double mosaic_ast_lap1d_neumann(
    const double *y, unsigned long long i, unsigned long long nx, unsigned long long nc, unsigned int c) {
    unsigned long long il = (i > 0ULL) ? (i - 1ULL) : 0ULL;
    unsigned long long ir = (i + 1ULL < nx) ? (i + 1ULL) : (nx - 1ULL);
    return (y[il * nc + c] + y[ir * nc + c]) - 2.0 * y[i * nc + c];
}

__device__ __forceinline__ double mosaic_ast_lap1d_periodic(
    const double *y, unsigned long long i, unsigned long long nx, unsigned long long nc, unsigned int c) {
    unsigned long long il = (i > 0ULL) ? (i - 1ULL) : (nx - 1ULL);
    unsigned long long ir = (i + 1ULL < nx) ? (i + 1ULL) : 0ULL;
    return (y[il * nc + c] + y[ir * nc + c]) - 2.0 * y[i * nc + c];
}

__device__ __forceinline__ double mosaic_ast_lap2d_neumann(
    const double *y, unsigned long long i, unsigned long long j,
    unsigned long long nx, unsigned long long ny, unsigned long long nc, unsigned int c) {
    unsigned long long il = (i > 0ULL) ? (i - 1ULL) : 0ULL;
    unsigned long long ir = (i + 1ULL < nx) ? (i + 1ULL) : (nx - 1ULL);
    unsigned long long jd = (j > 0ULL) ? (j - 1ULL) : 0ULL;
    unsigned long long ju = (j + 1ULL < ny) ? (j + 1ULL) : (ny - 1ULL);
    double uC = y[(j * nx + i) * nc + c];
    double uR = y[(j * nx + ir) * nc + c];
    double uL = y[(j * nx + il) * nc + c];
    double uU = y[(ju * nx + i) * nc + c];
    double uD = y[(jd * nx + i) * nc + c];
    return (((uR + uL) + uU) + uD) - 4.0 * uC;
}

__device__ __forceinline__ double mosaic_ast_lap2d_periodic(
    const double *y, unsigned long long i, unsigned long long j,
    unsigned long long nx, unsigned long long ny, unsigned long long nc, unsigned int c) {
    unsigned long long il = (i > 0ULL) ? (i - 1ULL) : (nx - 1ULL);
    unsigned long long ir = (i + 1ULL < nx) ? (i + 1ULL) : 0ULL;
    unsigned long long jd = (j > 0ULL) ? (j - 1ULL) : (ny - 1ULL);
    unsigned long long ju = (j + 1ULL < ny) ? (j + 1ULL) : 0ULL;
    double uC = y[(j * nx + i) * nc + c];
    double uR = y[(j * nx + ir) * nc + c];
    double uL = y[(j * nx + il) * nc + c];
    double uU = y[(ju * nx + i) * nc + c];
    double uD = y[(jd * nx + i) * nc + c];
    return (((uR + uL) + uU) + uD) - 4.0 * uC;
}
)CU";

constexpr const char *kCudaKernelTrailer = R"CU(
struct MosaicErkTableau {
    double c[7];
    double A[7][7];
    double err_w[7];
    double dense_d[7];
};

__device__ __constant__ MosaicErkTableau kMosaicDopri5 = {
    {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
        {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
        {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0},
        {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0}
    },
    {71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0},
    {
        -12715105075.0 / 11282082432.0,
        0.0,
        87487479700.0 / 32700410799.0,
        -10690763975.0 / 1880347072.0,
        701980252875.0 / 199316789632.0,
        -1453857185.0 / 822651844.0,
        69997945.0 / 29380423.0
    }
};

__device__ __constant__ MosaicErkTableau kMosaicTsit5 = {
    {0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.161, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.008480655492356992, 0.3354806554923570, 0.0, 0.0, 0.0, 0.0, 0.0},
        {2.8971530571054944, -6.359448489975075, 4.362295432869581, 0.0, 0.0, 0.0, 0.0},
        {5.32586482843926, -11.74888356406283, 7.495539342889836, -0.09249506636175525, 0.0, 0.0, 0.0},
        {5.86145544294642, -12.92096931784711, 8.159367898576159, -0.07158497328140100, -0.02826905039406838, 0.0, 0.0},
        {0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774, 0.0}
    },
    {0.001780011052236019, 0.0008164344596214759, -0.007880878010234571, 0.14471100717326268, -0.5823571654526107, 0.45808210592923904, -1.0 / 66.0},
    {
        -0.9094322442332105,
        0.1675905547539352,
        1.8545989824582099,
        -4.869163534275712,
        0.38023592987152477,
        2.098977270253027,
        1.2771930411722257
    }
};

struct MosaicNvrtcTrajSummary {
    double last_t;
    double last_h;
    double last_wrms;
    unsigned long long accepted_steps;
    unsigned long long rejected_steps;
    unsigned long long rhs_evals;
    unsigned long long next_output_idx;
    int status_code;
    int reserved;
};

struct MosaicNvrtcErkCtrl {
    double t_cur;
    double h_prop;
    double h_acc;
    double err_acc;
    double last_wrms;
    unsigned long long attempts;
    unsigned long long accepted_steps;
    unsigned long long rejected_steps;
    unsigned long long rhs_evals;
    unsigned long long next_out_idx;
    int has_acc_history;
    int prev_rejected;
    int f0_valid;
    int y_cur_slot;
    int k0_slot;
    int k6_slot;
    int stop_flag;
    int status_code;
};

__device__ __forceinline__ double mosaic_clamp_d(double x, double lo, double hi) {
    return fmin(fmax(x, lo), hi);
}

__device__ __forceinline__ double mosaic_warp_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ int mosaic_warp_or(int val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val |= __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

extern "C" __global__ void mosaic_nvrtc_rhs_kernel(
    double t,
    const double *y,
    const double *p,
    unsigned long long nx,
    unsigned long long ny,
    unsigned long long nc,
    double *f_out) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = nx * ny * nc;
    if (idx >= total) return;
    unsigned long long cell = idx / nc;
    unsigned int comp = (unsigned int)(idx - cell * nc);
    unsigned long long j = cell / nx;
    unsigned long long i = cell - j * nx;
    f_out[idx] = mosaic_ast_rhs_comp(comp, t, y, p, i, j, nx, ny, nc);
}

extern "C" __global__ void mosaic_nvrtc_jvp_kernel(
    double t,
    const double *y,
    const double *v,
    const double *p,
    unsigned long long nx,
    unsigned long long ny,
    unsigned long long nc,
    double *f_out_opt,
    double *jv_out) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = nx * ny * nc;
    if (idx >= total) return;
    unsigned long long cell = idx / nc;
    unsigned int comp = (unsigned int)(idx - cell * nc);
    unsigned long long j = cell / nx;
    unsigned long long i = cell - j * nx;
    MosaicDual64 d = mosaic_ast_jvp_comp(comp, t, y, v, p, i, j, nx, ny, nc);
    if (f_out_opt != nullptr) {
        f_out_opt[idx] = d.val;
    }
    jv_out[idx] = d.dot;
}

extern "C" __global__ void mosaic_nvrtc_erk_traj_single_kernel(
    int method_id,
    int controller_kind,
    int fixed_step,
    unsigned long long nx,
    unsigned long long ny,
    unsigned long long nc,
    unsigned long long n_outputs,
    double rtol,
    double atol,
    double initial_step,
    double min_step,
    double max_step,
    double safety,
    double min_factor,
    double max_factor,
    double reject_max_factor,
    unsigned long long max_attempts,
    const double *p,
    const double *t_sched,
    double *y_buf,
    double *k_buf,
    double *y_stage,
    double *traj_out,
    MosaicNvrtcTrajSummary *summary_out) {
    __shared__ MosaicNvrtcErkCtrl s_ctrl;
    __shared__ double s_red[8];
    __shared__ int s_int_red[8];

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5u;
    const unsigned int lane = tid & 31u;
    const unsigned long long dim = nx * ny * nc;
    const MosaicErkTableau &tab = (method_id == 1) ? kMosaicTsit5 : kMosaicDopri5;

    if (tid == 0u) {
        double t0 = t_sched[0];
        double tf = t_sched[n_outputs - 1ULL];
        double span = tf - t0;
        double h0 = (initial_step > 0.0) ? initial_step : fmin(1.0e-2, 0.1 * span);
        h0 = fmin(h0, fmin(max_step, span));
        s_ctrl.t_cur = t0;
        s_ctrl.h_prop = h0;
        s_ctrl.h_acc = 0.0;
        s_ctrl.err_acc = 1.0;
        s_ctrl.last_wrms = 0.0;
        s_ctrl.attempts = 0ULL;
        s_ctrl.accepted_steps = 0ULL;
        s_ctrl.rejected_steps = 0ULL;
        s_ctrl.rhs_evals = 0ULL;
        s_ctrl.next_out_idx = 1ULL;
        s_ctrl.has_acc_history = 0;
        s_ctrl.prev_rejected = 0;
        s_ctrl.f0_valid = 0;
        s_ctrl.y_cur_slot = 0;
        s_ctrl.k0_slot = 0;
        s_ctrl.k6_slot = 6;
        s_ctrl.stop_flag = 0;
        s_ctrl.status_code = 0;
        if (!(h0 > 0.0) || !isfinite(h0)) {
            s_ctrl.stop_flag = 1;
            s_ctrl.status_code = 1;
        }
    }
    for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
        traj_out[idx] = y_buf[idx];
    }
    __syncthreads();

    const double t_final = t_sched[n_outputs - 1ULL];

    while (true) {
        const int stop_local = s_ctrl.stop_flag;
        const double t_cur = s_ctrl.t_cur;
        const double h_prop = s_ctrl.h_prop;
        const int y_cur_slot = s_ctrl.y_cur_slot;
        const int y_trial_slot = 1 - y_cur_slot;
        const int k0_slot = s_ctrl.k0_slot;
        const int k6_slot = s_ctrl.k6_slot;
        const int f0_valid = s_ctrl.f0_valid;
        const unsigned long long next_out_idx = s_ctrl.next_out_idx;
        const unsigned long long attempts = s_ctrl.attempts;
        __syncthreads();

        if (stop_local != 0 || t_cur >= t_final || next_out_idx >= n_outputs) {
            break;
        }

        const double next_obs = fixed_step ? t_sched[next_out_idx] : t_final;
        double h = h_prop;
        int clipped = 0;
        const double rem = next_obs - t_cur;
        const double t_snap = 16.0 * 2.220446049250313e-16 * fmax(fabs(t_cur), fabs(next_obs));
        if (h >= rem || t_cur + h >= next_obs || (rem > h && (rem - h) <= t_snap)) {
            h = rem;
            clipped = 1;
        }

        if (attempts >= max_attempts) {
            if (tid == 0u) {
                s_ctrl.stop_flag = 1;
                s_ctrl.status_code = 7;
            }
            __syncthreads();
            break;
        }
        if (h < min_step || !(t_cur + h > t_cur) || !isfinite(h)) {
            if (tid == 0u) {
                s_ctrl.stop_flag = 1;
                s_ctrl.status_code = 2;
            }
            __syncthreads();
            break;
        }

        const double *y_cur = y_buf + (unsigned long long)y_cur_slot * dim;
        double *y_trial = y_buf + (unsigned long long)y_trial_slot * dim;
        double *k0_ptr = k_buf + (unsigned long long)k0_slot * dim;

        if (f0_valid == 0) {
            int local_bad = 0;
            for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
                unsigned long long cell = idx / nc;
                unsigned int comp = (unsigned int)(idx - cell * nc);
                unsigned long long j = cell / nx;
                unsigned long long i = cell - j * nx;
                double val = mosaic_ast_rhs_comp(comp, t_cur, y_cur, p, i, j, nx, ny, nc);
                k0_ptr[idx] = val;
                if (!isfinite(val)) local_bad = 1;
            }
            int wb = mosaic_warp_or(local_bad);
            if (lane == 0u) s_int_red[warp] = wb;
            __syncthreads();
            int bad = 0;
            if (warp == 0u) {
                int v = (lane < 8u) ? s_int_red[lane] : 0;
                bad = mosaic_warp_or(v);
                if (lane == 0u) s_int_red[0] = bad;
            }
            __syncthreads();
            bad = s_int_red[0];
            __syncthreads();
            if (tid == 0u) {
                s_ctrl.rhs_evals += 1ULL;
                if (bad != 0) {
                    s_ctrl.stop_flag = 1;
                    s_ctrl.status_code = 2;
                }
            }
            __syncthreads();
            if (bad != 0) break;
        }

        int stage_bad = 0;
        unsigned long long stage_rhs_count = 0ULL;
        for (int s = 1; s < 7; ++s) {
            const int ks_slot = (s == 6) ? k6_slot : s;
            double *ks_ptr = k_buf + (unsigned long long)ks_slot * dim;
            double *dst_y = (s == 6) ? y_trial : y_stage;
            int local_bad = 0;
            for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
                double acc = y_cur[idx];
                for (int r = 0; r < s; ++r) {
                    double a_sr = tab.A[s][r];
                    if (a_sr != 0.0) {
                        const int kr_slot = (r == 0) ? k0_slot : r;
                        acc += (h * a_sr) * k_buf[(unsigned long long)kr_slot * dim + idx];
                    }
                }
                dst_y[idx] = acc;
                if (!isfinite(acc)) local_bad = 1;
            }
            int wb = mosaic_warp_or(local_bad);
            if (lane == 0u) s_int_red[warp] = wb;
            __syncthreads();
            if (warp == 0u) {
                int v = (lane < 8u) ? s_int_red[lane] : 0;
                int b = mosaic_warp_or(v);
                if (lane == 0u) s_int_red[0] = b;
            }
            __syncthreads();
            int b = s_int_red[0];
            __syncthreads();
            if (b != 0) {
                stage_bad = 1;
                break;
            }

            const double ts = (s >= 5) ? (clipped ? next_obs : (t_cur + h)) : (t_cur + tab.c[s] * h);
            stage_rhs_count += 1ULL;
            local_bad = 0;
            for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
                unsigned long long cell = idx / nc;
                unsigned int comp = (unsigned int)(idx - cell * nc);
                unsigned long long j = cell / nx;
                unsigned long long i = cell - j * nx;
                double val = mosaic_ast_rhs_comp(comp, ts, dst_y, p, i, j, nx, ny, nc);
                ks_ptr[idx] = val;
                if (!isfinite(val)) local_bad = 1;
            }
            wb = mosaic_warp_or(local_bad);
            if (lane == 0u) s_int_red[warp] = wb;
            __syncthreads();
            if (warp == 0u) {
                int v = (lane < 8u) ? s_int_red[lane] : 0;
                int b2 = mosaic_warp_or(v);
                if (lane == 0u) s_int_red[0] = b2;
            }
            __syncthreads();
            int b2 = s_int_red[0];
            __syncthreads();
            if (b2 != 0) {
                stage_bad = 1;
                break;
            }
        }

        if (stage_bad != 0) {
            if (tid == 0u) {
                s_ctrl.attempts += 1ULL;
                s_ctrl.rhs_evals += stage_rhs_count;
                s_ctrl.rejected_steps += 1ULL;
                if (fixed_step) {
                    s_ctrl.stop_flag = 1;
                    s_ctrl.status_code = 2;
                } else {
                    s_ctrl.h_prop = h * reject_max_factor;
                    s_ctrl.prev_rejected = 1;
                }
            }
            __syncthreads();
            continue;
        }

        double local_sq = 0.0;
        int local_scale_bad = 0;
        if (!fixed_step) {
            for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
                double ek = 0.0;
                for (int r = 0; r < 7; ++r) {
                    double ew = tab.err_w[r];
                    if (ew != 0.0) {
                        const int kr_slot = (r == 0) ? k0_slot : ((r == 6) ? k6_slot : r);
                        ek += ew * k_buf[(unsigned long long)kr_slot * dim + idx];
                    }
                }
                ek *= h;
                double sc = atol + rtol * fmax(fabs(y_cur[idx]), fabs(y_trial[idx]));
                if (!isfinite(sc) || sc < 0.0 || !isfinite(ek)) {
                    local_scale_bad = 1;
                } else if (sc == 0.0) {
                    if (ek != 0.0) local_sq = __longlong_as_double(0x7ff0000000000000LL);
                } else {
                    double ratio = ek / sc;
                    local_sq += ratio * ratio;
                }
            }
        }

        int wb_sc = mosaic_warp_or(local_scale_bad);
        double ws_sq = mosaic_warp_sum(local_sq);
        if (lane == 0u) {
            s_int_red[warp] = wb_sc;
            s_red[warp] = ws_sq;
        }
        __syncthreads();
        if (warp == 0u) {
            int vb = (lane < 8u) ? s_int_red[lane] : 0;
            double vs = (lane < 8u) ? s_red[lane] : 0.0;
            int scale_bad = mosaic_warp_or(vb);
            double tot_sq = mosaic_warp_sum(vs);
            if (lane == 0u) {
                s_int_red[0] = scale_bad;
                s_red[0] = fixed_step ? 0.0 : sqrt(tot_sq / (double)dim);
            }
        }
        __syncthreads();
        const int scale_bad = s_int_red[0];
        const double err_norm = s_red[0];
        __syncthreads();

        const int accepted = (fixed_step != 0) || (scale_bad == 0 && isfinite(err_norm) && err_norm <= 1.0);
        if (accepted) {
            const double t_new = clipped ? next_obs : (t_cur + h);
            const double h_eff = clipped ? (next_obs - t_cur) : h;
            unsigned long long out_j = next_out_idx;
            while (out_j < n_outputs && t_sched[out_j] <= t_new) {
                const double tq = t_sched[out_j];
                double *dst = traj_out + out_j * dim;
                if (tq == t_cur) {
                    for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
                        dst[idx] = y_cur[idx];
                    }
                } else if (tq == t_new || !(h_eff > 0.0)) {
                    for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
                        dst[idx] = y_trial[idx];
                    }
                } else {
                    double theta = mosaic_clamp_d((tq - t_cur) / h_eff, 0.0, 1.0);
                    double one_m_th = 1.0 - theta;
                    const double *k6_ptr = k_buf + (unsigned long long)k6_slot * dim;
                    for (unsigned long long idx = tid; idx < dim; idx += blockDim.x) {
                        double r1 = y_cur[idx];
                        double r2 = y_trial[idx] - r1;
                        double r3 = h_eff * k0_ptr[idx] - r2;
                        double r4 = r2 - h_eff * k6_ptr[idx] - r3;
                        double r5 = 0.0;
                        for (int r = 0; r < 7; ++r) {
                            double dj = tab.dense_d[r];
                            if (dj != 0.0) {
                                const int kr_slot = (r == 0) ? k0_slot : ((r == 6) ? k6_slot : r);
                                r5 += dj * k_buf[(unsigned long long)kr_slot * dim + idx];
                            }
                        }
                        r5 *= h_eff;
                        dst[idx] = r1 + theta * (r2 + one_m_th * (r3 + theta * (r4 + one_m_th * r5)));
                    }
                }
                out_j += 1ULL;
            }
            if (tid == 0u) {
                s_ctrl.attempts += 1ULL;
                s_ctrl.rhs_evals += stage_rhs_count;
                s_ctrl.accepted_steps += 1ULL;
                s_ctrl.last_wrms = err_norm;
                s_ctrl.y_cur_slot = y_trial_slot;
                s_ctrl.k0_slot = k6_slot;
                s_ctrl.k6_slot = k0_slot;
                s_ctrl.f0_valid = 1;
                s_ctrl.next_out_idx = out_j;

                if (fixed_step) {
                    s_ctrl.t_cur = t_new;
                    s_ctrl.h_acc = h_eff;
                    s_ctrl.h_prop = initial_step;
                } else {
                    double factor = max_factor;
                    if (err_norm > 0.0) {
                        double f_i = mosaic_clamp_d(safety * pow(err_norm, -0.2), min_factor, max_factor);
                        factor = f_i;
                        if (controller_kind == 2 && s_ctrl.has_acc_history && !clipped) {
                            double err_prev = fmax(1.0e-2, s_ctrl.err_acc);
                            double f_p = mosaic_clamp_d(
                                safety * (h / s_ctrl.h_acc) * pow(err_prev / (err_norm * err_norm), 0.2),
                                min_factor, max_factor);
                            factor = fmin(f_i, f_p);
                        } else if (controller_kind == 1 && s_ctrl.has_acc_history) {
                            double err_prev = fmax(1.0e-4, s_ctrl.err_acc);
                            factor = mosaic_clamp_d(
                                safety * pow(err_norm, -0.14) * pow(err_prev, 0.08),
                                min_factor, max_factor);
                        }
                    }
                    if (s_ctrl.prev_rejected) {
                        factor = fmin(factor, 1.0);
                    }
                    if (!clipped) {
                        s_ctrl.h_prop = fmin(max_step, h * factor);
                        s_ctrl.h_acc = h;
                        s_ctrl.err_acc = err_norm;
                        s_ctrl.has_acc_history = 1;
                        s_ctrl.prev_rejected = 0;
                        s_ctrl.t_cur = t_cur + h;
                    } else {
                        if (h >= 0.5 * h_prop) {
                            s_ctrl.h_prop = fmin(max_step, fmax(h_prop, h * factor));
                            s_ctrl.prev_rejected = 0;
                        }
                        s_ctrl.t_cur = next_obs;
                    }
                }
                if (s_ctrl.t_cur >= t_final || out_j >= n_outputs) {
                    s_ctrl.stop_flag = 1;
                    s_ctrl.status_code = 0;
                }
            }
            __syncthreads();
        } else {
            if (tid == 0u) {
                s_ctrl.attempts += 1ULL;
                s_ctrl.rhs_evals += stage_rhs_count;
                s_ctrl.rejected_steps += 1ULL;
                s_ctrl.last_wrms = err_norm;
                double factor = reject_max_factor;
                if (scale_bad == 0 && isfinite(err_norm) && err_norm > 0.0) {
                    factor = mosaic_clamp_d(safety * pow(err_norm, -0.2), min_factor, reject_max_factor);
                }
                s_ctrl.h_prop = h * factor;
                s_ctrl.prev_rejected = 1;
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        summary_out->last_t = s_ctrl.t_cur;
        summary_out->last_h = s_ctrl.h_acc > 0.0 ? s_ctrl.h_acc : s_ctrl.h_prop;
        summary_out->last_wrms = s_ctrl.last_wrms;
        summary_out->accepted_steps = s_ctrl.accepted_steps;
        summary_out->rejected_steps = s_ctrl.rejected_steps;
        summary_out->rhs_evals = s_ctrl.rhs_evals;
        summary_out->next_output_idx = s_ctrl.next_out_idx;
        summary_out->status_code = s_ctrl.status_code;
        summary_out->reserved = 0;
    }
}
)CU";

/* --- CPU AST evaluator --- */

struct EvalCtx {
    const RhsAstProgram &prog;
    double t;
    const double *y;
    const double *v;
    const double *p;
    std::size_t i;
    std::size_t j;
    std::size_t nx;
    std::size_t ny;
    std::size_t nc;
    std::size_t cell_base;
};

double cpu_lap1d(const double *arr, std::size_t i, std::size_t nx, std::size_t nc, std::size_t c, bool periodic) noexcept {
    const std::size_t il = (i > 0u) ? (i - 1u) : (periodic ? (nx - 1u) : 0u);
    const std::size_t ir = (i + 1u < nx) ? (i + 1u) : (periodic ? 0u : (nx - 1u));
    return (arr[il * nc + c] + arr[ir * nc + c]) - 2.0 * arr[i * nc + c];
}

double cpu_lap2d(
    const double *arr, std::size_t i, std::size_t j,
    std::size_t nx, std::size_t ny, std::size_t nc, std::size_t c, bool periodic) noexcept {
    const std::size_t il = (i > 0u) ? (i - 1u) : (periodic ? (nx - 1u) : 0u);
    const std::size_t ir = (i + 1u < nx) ? (i + 1u) : (periodic ? 0u : (nx - 1u));
    const std::size_t jd = (j > 0u) ? (j - 1u) : (periodic ? (ny - 1u) : 0u);
    const std::size_t ju = (j + 1u < ny) ? (j + 1u) : (periodic ? 0u : (ny - 1u));
    const double uC = arr[(j * nx + i) * nc + c];
    const double uR = arr[(j * nx + ir) * nc + c];
    const double uL = arr[(j * nx + il) * nc + c];
    const double uU = arr[(ju * nx + i) * nc + c];
    const double uD = arr[(jd * nx + i) * nc + c];
    return (((uR + uL) + uU) + uD) - 4.0 * uC;
}

double eval_node_rhs(const EvalCtx &ctx, std::uint32_t id) noexcept {
    const AstNode &n = ctx.prog.nodes[id];
    switch (n.kind) {
    case NodeKind::Literal: return n.literal;
    case NodeKind::Time: return ctx.t;
    case NodeKind::StateRef:
        return (ctx.prog.domain_mode == DomainMode::Ode) ? ctx.y[n.index]
                                                         : ctx.y[ctx.cell_base + n.index];
    case NodeKind::ParamRef: return ctx.p[n.index];
    case NodeKind::Lap1DNeumann: return cpu_lap1d(ctx.y, ctx.i, ctx.nx, ctx.nc, n.index, false);
    case NodeKind::Lap1DPeriodic: return cpu_lap1d(ctx.y, ctx.i, ctx.nx, ctx.nc, n.index, true);
    case NodeKind::Lap2DNeumann: return cpu_lap2d(ctx.y, ctx.i, ctx.j, ctx.nx, ctx.ny, ctx.nc, n.index, false);
    case NodeKind::Lap2DPeriodic: return cpu_lap2d(ctx.y, ctx.i, ctx.j, ctx.nx, ctx.ny, ctx.nc, n.index, true);
    case NodeKind::Neg: return -eval_node_rhs(ctx, n.lhs);
    case NodeKind::Add: return eval_node_rhs(ctx, n.lhs) + eval_node_rhs(ctx, n.rhs);
    case NodeKind::Sub: return eval_node_rhs(ctx, n.lhs) - eval_node_rhs(ctx, n.rhs);
    case NodeKind::Mul: return eval_node_rhs(ctx, n.lhs) * eval_node_rhs(ctx, n.rhs);
    case NodeKind::Div: return eval_node_rhs(ctx, n.lhs) / eval_node_rhs(ctx, n.rhs);
    case NodeKind::Pow: return std::pow(eval_node_rhs(ctx, n.lhs), eval_node_rhs(ctx, n.rhs));
    case NodeKind::Sin: return std::sin(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Cos: return std::cos(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Tan: return std::tan(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Exp: return std::exp(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Log: return std::log(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Sqrt: return std::sqrt(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Tanh: return std::tanh(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Sinh: return std::sinh(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Cosh: return std::cosh(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Abs: return std::fabs(eval_node_rhs(ctx, n.lhs));
    case NodeKind::Min: return eval_min_scalar(eval_node_rhs(ctx, n.lhs), eval_node_rhs(ctx, n.rhs));
    case NodeKind::Max: return eval_max_scalar(eval_node_rhs(ctx, n.lhs), eval_node_rhs(ctx, n.rhs));
    }
    return std::numeric_limits<double>::quiet_NaN();
}

Dual64 eval_node_jvp(const EvalCtx &ctx, std::uint32_t id) noexcept {
    const AstNode &n = ctx.prog.nodes[id];
    switch (n.kind) {
    case NodeKind::Literal: return {n.literal, 0.0};
    case NodeKind::Time: return {ctx.t, 0.0};
    case NodeKind::StateRef:
        return (ctx.prog.domain_mode == DomainMode::Ode)
                   ? Dual64{ctx.y[n.index], ctx.v[n.index]}
                   : Dual64{ctx.y[ctx.cell_base + n.index], ctx.v[ctx.cell_base + n.index]};
    case NodeKind::ParamRef: return {ctx.p[n.index], 0.0};
    case NodeKind::Lap1DNeumann:
        return {cpu_lap1d(ctx.y, ctx.i, ctx.nx, ctx.nc, n.index, false),
                cpu_lap1d(ctx.v, ctx.i, ctx.nx, ctx.nc, n.index, false)};
    case NodeKind::Lap1DPeriodic:
        return {cpu_lap1d(ctx.y, ctx.i, ctx.nx, ctx.nc, n.index, true),
                cpu_lap1d(ctx.v, ctx.i, ctx.nx, ctx.nc, n.index, true)};
    case NodeKind::Lap2DNeumann:
        return {cpu_lap2d(ctx.y, ctx.i, ctx.j, ctx.nx, ctx.ny, ctx.nc, n.index, false),
                cpu_lap2d(ctx.v, ctx.i, ctx.j, ctx.nx, ctx.ny, ctx.nc, n.index, false)};
    case NodeKind::Lap2DPeriodic:
        return {cpu_lap2d(ctx.y, ctx.i, ctx.j, ctx.nx, ctx.ny, ctx.nc, n.index, true),
                cpu_lap2d(ctx.v, ctx.i, ctx.j, ctx.nx, ctx.ny, ctx.nc, n.index, true)};
    case NodeKind::Neg: return dual_neg(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Add: return dual_add(eval_node_jvp(ctx, n.lhs), eval_node_jvp(ctx, n.rhs));
    case NodeKind::Sub: return dual_sub(eval_node_jvp(ctx, n.lhs), eval_node_jvp(ctx, n.rhs));
    case NodeKind::Mul: return dual_mul(eval_node_jvp(ctx, n.lhs), eval_node_jvp(ctx, n.rhs));
    case NodeKind::Div: return dual_div(eval_node_jvp(ctx, n.lhs), eval_node_jvp(ctx, n.rhs));
    case NodeKind::Pow: return dual_pow(eval_node_jvp(ctx, n.lhs), eval_node_jvp(ctx, n.rhs));
    case NodeKind::Sin: return dual_sin(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Cos: return dual_cos(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Tan: return dual_tan(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Exp: return dual_exp(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Log: return dual_log(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Sqrt: return dual_sqrt(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Tanh: return dual_tanh(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Sinh: return dual_sinh(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Cosh: return dual_cosh(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Abs: return dual_abs(eval_node_jvp(ctx, n.lhs));
    case NodeKind::Min: return dual_min(eval_node_jvp(ctx, n.lhs), eval_node_jvp(ctx, n.rhs));
    case NodeKind::Max: return dual_max(eval_node_jvp(ctx, n.lhs), eval_node_jvp(ctx, n.rhs));
    }
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    return {qnan, qnan};
}

bool checked_mul(std::size_t a, std::size_t b, std::size_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<std::size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool all_finite(const double *x, std::size_t n) noexcept {
    if (n == 0u) return true;
    if (x == nullptr) return false;
    for (std::size_t i = 0u; i < n; ++i) {
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

/* Exact DOPRI5 & TSIT5 tableaux matching cpp/integrators/dopri5_session.cpp. */
struct HostErkTableau {
    double c[7];
    double A[7][7];
    double err_w[7];
    double dense_d[7];
};

constexpr HostErkTableau kHostDopri5{
    {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
        {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
        {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0},
        {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0},
    },
    {71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0},
    {
        -12715105075.0 / 11282082432.0,
        0.0,
        87487479700.0 / 32700410799.0,
        -10690763975.0 / 1880347072.0,
        701980252875.0 / 199316789632.0,
        -1453857185.0 / 822651844.0,
        69997945.0 / 29380423.0,
    },
};

constexpr HostErkTableau kHostTsit5{
    {0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0},
    {
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {0.161, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {-0.008480655492356992, 0.3354806554923570, 0.0, 0.0, 0.0, 0.0, 0.0},
        {2.8971530571054944, -6.359448489975075, 4.362295432869581, 0.0, 0.0, 0.0, 0.0},
        {5.32586482843926, -11.74888356406283, 7.495539342889836, -0.09249506636175525, 0.0, 0.0, 0.0},
        {5.86145544294642, -12.92096931784711, 8.159367898576159, -0.07158497328140100, -0.02826905039406838, 0.0, 0.0},
        {0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774, 0.0},
    },
    {0.001780011052236019, 0.0008164344596214759, -0.007880878010234571, 0.14471100717326268, -0.5823571654526107, 0.45808210592923904, -1.0 / 66.0},
    {
        -0.9094322442332105,
        0.1675905547539352,
        1.8545989824582099,
        -4.869163534275712,
        0.38023592987152477,
        2.098977270253027,
        1.2771930411722257,
    },
};

}  // namespace

bool validate_domain_dims(
    DomainMode mode,
    std::size_t num_components,
    std::size_t nx,
    std::size_t ny,
    std::size_t &out_dim) noexcept {
    if (num_components == 0u || num_components > kMaxComponents) return false;
    if (nx == 0u || ny == 0u) return false;
    if (mode == DomainMode::Ode) {
        if (nx != 1u || ny != 1u) return false;
        out_dim = num_components;
        return true;
    }
    if (mode == DomainMode::Stencil1D) {
        if (ny != 1u) return false;
        std::size_t dim = 0u;
        if (!checked_mul(nx, num_components, dim) || dim == 0u || dim > kMaxStateDim) return false;
        out_dim = dim;
        return true;
    }
    if (mode == DomainMode::Stencil2D) {
        std::size_t cells = 0u;
        std::size_t dim = 0u;
        if (!checked_mul(nx, ny, cells) || !checked_mul(cells, num_components, dim) ||
            dim == 0u || dim > kMaxStateDim) {
            return false;
        }
        out_dim = dim;
        return true;
    }
    return false;
}

mosaic_status parse_and_validate(
    const RhsAstSpec &spec,
    RhsAstProgram &out,
    std::string &err) {
    out = RhsAstProgram{};
    err.clear();

    if (spec.domain_mode != DomainMode::Ode &&
        spec.domain_mode != DomainMode::Stencil1D &&
        spec.domain_mode != DomainMode::Stencil2D) {
        err = "invalid domain_mode";
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec.lap1d_boundary != StencilBoundary::ZeroNeumann &&
        spec.lap1d_boundary != StencilBoundary::Periodic) {
        err = "invalid lap1d_boundary";
        return MOSAIC_INVALID_ARGUMENT;
    }

    const std::size_t max_comp = std::min(spec.max_components, kMaxComponents);
    const std::size_t max_depth = std::min(spec.max_ast_depth, kMaxAstDepth);
    const std::size_t max_tokens = std::min(spec.max_ast_tokens, kMaxAstTokens);
    if (max_comp == 0u || max_depth == 0u || max_tokens == 0u) {
        err = "resource limits must be positive";
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec.num_components == 0u || spec.num_components > max_comp) {
        err = "num_components out of allowed range [1, max_components]";
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec.num_params > kMaxParams) {
        err = "num_params exceeds kMaxParams (256)";
        return MOSAIC_INVALID_ARGUMENT;
    }
    std::size_t total_dim = 0u;
    if (!validate_domain_dims(spec.domain_mode, spec.num_components, spec.grid_nx, spec.grid_ny, total_dim)) {
        err = "invalid grid dimensions for domain_mode";
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (spec.expressions.size() != spec.num_components) {
        err = "expressions.size() must equal num_components";
        return MOSAIC_INVALID_ARGUMENT;
    }

    RhsAstProgram prog{};
    prog.domain_mode = spec.domain_mode;
    prog.lap1d_boundary = spec.lap1d_boundary;
    prog.num_components = spec.num_components;
    prog.num_params = spec.num_params;
    prog.roots.resize(spec.num_components, 0u);
    prog.nodes.reserve(spec.num_components * 8u);

    std::vector<Token> tokens;
    for (std::size_t c = 0u; c < spec.num_components; ++c) {
        if (!tokenize(spec.expressions[c], max_tokens, tokens, err)) {
            err = "component " + std::to_string(c) + ": " + err;
            return MOSAIC_INVALID_ARGUMENT;
        }
        const std::size_t expr_tokens = tokens.size() - 1u; /* exclude End sentinel */
        prog.max_tokens_seen = std::max(prog.max_tokens_seen, expr_tokens);
        prog.total_tokens += expr_tokens;

        Parser parser(
            tokens,
            spec.domain_mode,
            spec.lap1d_boundary,
            spec.num_components,
            spec.num_params,
            max_depth,
            prog.nodes,
            err);
        std::uint32_t root = 0u;
        std::size_t depth_seen = 0u;
        if (!parser.parse_root(root, depth_seen)) {
            err = "component " + std::to_string(c) + ": " + err;
            return MOSAIC_INVALID_ARGUMENT;
        }
        prog.roots[c] = root;
        prog.max_depth_seen = std::max(prog.max_depth_seen, depth_seen);
    }

    prog.canonical_digest64 = compute_ast_digest64(prog);
    out = std::move(prog);
    return MOSAIC_OK;
}

std::string emit_cuda_device_functions(const RhsAstProgram &program) {
    std::string out;
    out.reserve(4096u + program.nodes.size() * 48u);
    out += kCudaPrologue;
    out += "\n__device__ double mosaic_ast_rhs_comp(\n"
           "    unsigned int comp, double t, const double *y, const double *p,\n"
           "    unsigned long long i, unsigned long long j,\n"
           "    unsigned long long nx, unsigned long long ny, unsigned long long nc) {\n"
           "    (void)t; (void)y; (void)p; (void)i; (void)j; (void)nx; (void)ny; (void)nc;\n";
    if (program.domain_mode != DomainMode::Ode) {
        out += "    unsigned long long cell_base = (j * nx + i) * nc;\n";
    }
    out += "    switch (comp) {\n";
    for (std::size_t c = 0u; c < program.roots.size(); ++c) {
        out += "    case ";
        out += std::to_string(c);
        out += "u: return ";
        emit_rhs_expr(program, program.roots[c], out);
        out += ";\n";
    }
    out += "    default: return mosaic_qnan();\n    }\n}\n\n";

    out += "__device__ MosaicDual64 mosaic_ast_jvp_comp(\n"
           "    unsigned int comp, double t, const double *y, const double *v, const double *p,\n"
           "    unsigned long long i, unsigned long long j,\n"
           "    unsigned long long nx, unsigned long long ny, unsigned long long nc) {\n"
           "    (void)t; (void)y; (void)v; (void)p; (void)i; (void)j; (void)nx; (void)ny; (void)nc;\n";
    if (program.domain_mode != DomainMode::Ode) {
        out += "    unsigned long long cell_base = (j * nx + i) * nc;\n";
    }
    out += "    switch (comp) {\n";
    for (std::size_t c = 0u; c < program.roots.size(); ++c) {
        out += "    case ";
        out += std::to_string(c);
        out += "u: return ";
        emit_dual_expr(program, program.roots[c], out);
        out += ";\n";
    }
    out += "    default: { double qn = mosaic_qnan(); return mosaic_d_make(qn, qn); }\n    }\n}\n";
    return out;
}

std::string emit_cuda_kernel_unit(const RhsAstProgram &program) {
    std::string out = emit_cuda_device_functions(program);
    out += "\n";
    out += kCudaKernelTrailer;
    return out;
}

mosaic_status eval_rhs_cpu(
    const RhsAstProgram &program,
    double t,
    const double *y,
    std::size_t y_len,
    const double *params,
    std::size_t params_len,
    std::size_t nx,
    std::size_t ny,
    double *out_f) noexcept {
    std::size_t expected_dim = 0u;
    if (!validate_domain_dims(program.domain_mode, program.num_components, nx, ny, expected_dim)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (program.roots.size() != program.num_components || y == nullptr || out_f == nullptr ||
        y_len != expected_dim || params_len != program.num_params ||
        (params_len > 0u && params == nullptr) || !std::isfinite(t) ||
        !all_finite(y, y_len) || !all_finite(params, params_len)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t nc = program.num_components;
    bool ok = true;
    for (std::size_t j = 0u; j < ny; ++j) {
        for (std::size_t i = 0u; i < nx; ++i) {
            const std::size_t cell_base = (j * nx + i) * nc;
            EvalCtx ctx{program, t, y, nullptr, params, i, j, nx, ny, nc, cell_base};
            for (std::size_t c = 0u; c < nc; ++c) {
                const double val = eval_node_rhs(ctx, program.roots[c]);
                out_f[cell_base + c] = val;
                if (!std::isfinite(val)) ok = false;
            }
        }
    }
    return ok ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status eval_jvp_cpu(
    const RhsAstProgram &program,
    double t,
    const double *y,
    const double *v,
    std::size_t y_len,
    const double *params,
    std::size_t params_len,
    std::size_t nx,
    std::size_t ny,
    double *out_f_opt,
    double *out_jv) noexcept {
    std::size_t expected_dim = 0u;
    if (!validate_domain_dims(program.domain_mode, program.num_components, nx, ny, expected_dim)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (program.roots.size() != program.num_components || y == nullptr || v == nullptr ||
        out_jv == nullptr || y_len != expected_dim || params_len != program.num_params ||
        (params_len > 0u && params == nullptr) || !std::isfinite(t) ||
        !all_finite(y, y_len) || !all_finite(v, y_len) || !all_finite(params, params_len)) {
        return MOSAIC_INVALID_ARGUMENT;
    }
    const std::size_t nc = program.num_components;
    bool ok = true;
    for (std::size_t j = 0u; j < ny; ++j) {
        for (std::size_t i = 0u; i < nx; ++i) {
            const std::size_t cell_base = (j * nx + i) * nc;
            EvalCtx ctx{program, t, y, v, params, i, j, nx, ny, nc, cell_base};
            for (std::size_t c = 0u; c < nc; ++c) {
                const Dual64 d = eval_node_jvp(ctx, program.roots[c]);
                if (out_f_opt != nullptr) out_f_opt[cell_base + c] = d.val;
                out_jv[cell_base + c] = d.dot;
                if (!std::isfinite(d.val) || !std::isfinite(d.dot)) ok = false;
            }
        }
    }
    return ok ? MOSAIC_OK : MOSAIC_NUMERICAL_FAILURE;
}

mosaic_status solve_trajectory_cpu(
    const RhsAstProgram &program,
    const AstTrajectoryConfig &cfg,
    const double *y0,
    std::size_t y_len,
    const double *params,
    std::size_t params_len,
    std::size_t nx,
    std::size_t ny,
    const double *t_schedule,
    std::size_t n_outputs,
    double *traj_out,
    AstTrajectoryStats &stats_out) noexcept {
    stats_out = AstTrajectoryStats{};
    std::size_t dim = 0u;
    if (!validate_domain_dims(program.domain_mode, program.num_components, nx, ny, dim)) {
        stats_out.status = MOSAIC_INVALID_ARGUMENT;
        return MOSAIC_INVALID_ARGUMENT;
    }
    if (y0 == nullptr || t_schedule == nullptr || traj_out == nullptr ||
        y_len != dim || params_len != program.num_params ||
        (params_len > 0u && params == nullptr) ||
        n_outputs < 2u || n_outputs > kMaxOutputs ||
        !all_finite(y0, dim) || !all_finite(params, params_len)) {
        stats_out.status = MOSAIC_INVALID_ARGUMENT;
        return MOSAIC_INVALID_ARGUMENT;
    }
    for (std::size_t k = 0u; k < n_outputs; ++k) {
        if (!std::isfinite(t_schedule[k]) || (k > 0u && !(t_schedule[k] > t_schedule[k - 1u]))) {
            stats_out.status = MOSAIC_INVALID_ARGUMENT;
            return MOSAIC_INVALID_ARGUMENT;
        }
    }
    if (!std::isfinite(cfg.rtol) || cfg.rtol < 0.0 ||
        !std::isfinite(cfg.atol) || cfg.atol < 0.0 ||
        !std::isfinite(cfg.min_step) || cfg.min_step <= 0.0 ||
        !std::isfinite(cfg.max_step) || cfg.max_step <= 0.0 ||
        !std::isfinite(cfg.initial_step) || cfg.initial_step < 0.0 ||
        !std::isfinite(cfg.safety) || cfg.safety <= 0.0 || cfg.safety >= 1.0 ||
        !std::isfinite(cfg.min_factor) || cfg.min_factor <= 0.0 ||
        !std::isfinite(cfg.max_factor) || cfg.max_factor < cfg.min_factor ||
        !std::isfinite(cfg.reject_max_factor) || cfg.reject_max_factor <= 0.0 ||
        cfg.reject_max_factor > 1.0 || cfg.max_attempts == 0u ||
        (cfg.fixed_step && !(cfg.initial_step > 0.0))) {
        stats_out.status = MOSAIC_INVALID_ARGUMENT;
        return MOSAIC_INVALID_ARGUMENT;
    }

    try {
        const HostErkTableau &tab = (cfg.method == RkMethod::Tsit5) ? kHostTsit5 : kHostDopri5;
        std::vector<double> y_stage(dim, 0.0);
        std::vector<double> k_buf(7u * dim, 0.0);
        std::memcpy(traj_out, y0, dim * sizeof(double));

        double t_cur = t_schedule[0];
        const double t_final = t_schedule[n_outputs - 1u];
        const double span = t_final - t_cur;
        double h_prop = (cfg.initial_step > 0.0) ? cfg.initial_step : std::min(1.0e-2, 0.1 * span);
        h_prop = std::min(h_prop, std::min(cfg.max_step, span));
        if (!(h_prop > 0.0) || !std::isfinite(h_prop)) {
            stats_out.status = MOSAIC_INVALID_ARGUMENT;
            return MOSAIC_INVALID_ARGUMENT;
        }

        double h_acc = 0.0;
        double err_acc = 1.0;
        bool has_acc_history = false;
        bool prev_rejected = false;
        bool f0_valid = false;
        int y_cur_slot = 0;
        int k0_slot = 0;
        int k6_slot = 6;
        std::uint64_t attempts = 0u;
        std::size_t next_out_idx = 1u;

        std::vector<double> y_buf(2u * dim, 0.0);
        std::memcpy(y_buf.data(), y0, dim * sizeof(double));
        mosaic_status final_status = MOSAIC_OK;

        while (t_cur < t_final && next_out_idx < n_outputs) {
            if (attempts >= cfg.max_attempts) {
                final_status = MOSAIC_RESOURCE_EXHAUSTED;
                break;
            }
            const double next_obs = cfg.fixed_step ? t_schedule[next_out_idx] : t_final;
            double h = h_prop;
            bool clipped = false;
            const double rem = next_obs - t_cur;
            const double t_snap = 16.0 * std::numeric_limits<double>::epsilon() *
                                  std::max(std::fabs(t_cur), std::fabs(next_obs));
            if (h >= rem || t_cur + h >= next_obs || (rem > h && (rem - h) <= t_snap)) {
                h = rem;
                clipped = true;
            }
            if (h < cfg.min_step || !(t_cur + h > t_cur) || !std::isfinite(h)) {
                final_status = MOSAIC_NUMERICAL_FAILURE;
                break;
            }

            const double *y_c = y_buf.data() + static_cast<std::size_t>(y_cur_slot) * dim;
            double *y_t = y_buf.data() + static_cast<std::size_t>(1 - y_cur_slot) * dim;
            double *k0_ptr = k_buf.data() + static_cast<std::size_t>(k0_slot) * dim;
            double *k6_ptr = k_buf.data() + static_cast<std::size_t>(k6_slot) * dim;

            if (!f0_valid) {
                ++stats_out.rhs_evals;
                const mosaic_status rc = eval_rhs_cpu(program, t_cur, y_c, dim, params, params_len, nx, ny, k0_ptr);
                if (rc != MOSAIC_OK) {
                    final_status = rc;
                    break;
                }
                f0_valid = true;
            }

            bool stage_bad = false;
            for (int s = 1; s < 7; ++s) {
                const int ks_slot = (s == 6) ? k6_slot : s;
                double *ks_ptr = k_buf.data() + static_cast<std::size_t>(ks_slot) * dim;
                double *dst_y = (s == 6) ? y_t : y_stage.data();
                for (std::size_t idx = 0u; idx < dim; ++idx) {
                    double acc = y_c[idx];
                    for (int r = 0; r < s; ++r) {
                        const double a_sr = tab.A[s][r];
                        if (a_sr != 0.0) {
                            const int kr_slot = (r == 0) ? k0_slot : r;
                            acc += (h * a_sr) * k_buf[static_cast<std::size_t>(kr_slot) * dim + idx];
                        }
                    }
                    dst_y[idx] = acc;
                    if (!std::isfinite(acc)) stage_bad = true;
                }
                if (stage_bad) break;
                const double ts = (s >= 5) ? (clipped ? next_obs : (t_cur + h)) : (t_cur + tab.c[s] * h);
                ++stats_out.rhs_evals;
                if (eval_rhs_cpu(program, ts, dst_y, dim, params, params_len, nx, ny, ks_ptr) != MOSAIC_OK) {
                    stage_bad = true;
                    break;
                }
            }

            ++attempts;
            if (stage_bad) {
                ++stats_out.rejected_steps;
                if (cfg.fixed_step) {
                    final_status = MOSAIC_NUMERICAL_FAILURE;
                    break;
                }
                h_prop = h * cfg.reject_max_factor;
                prev_rejected = true;
                continue;
            }

            double err_norm = 0.0;
            bool scale_bad = false;
            if (!cfg.fixed_step) {
                double sq_sum = 0.0;
                for (std::size_t idx = 0u; idx < dim; ++idx) {
                    double ek = 0.0;
                    for (int r = 0; r < 7; ++r) {
                        const double ew = tab.err_w[r];
                        if (ew != 0.0) {
                            const int kr_slot = (r == 0) ? k0_slot : ((r == 6) ? k6_slot : r);
                            ek += ew * k_buf[static_cast<std::size_t>(kr_slot) * dim + idx];
                        }
                    }
                    ek *= h;
                    const double sc = cfg.atol + cfg.rtol * std::max(std::fabs(y_c[idx]), std::fabs(y_t[idx]));
                    if (!std::isfinite(sc) || sc < 0.0 || !std::isfinite(ek)) {
                        scale_bad = true;
                        break;
                    }
                    if (sc == 0.0) {
                        if (ek != 0.0) {
                            sq_sum = std::numeric_limits<double>::infinity();
                            break;
                        }
                    } else {
                        const double ratio = ek / sc;
                        sq_sum += ratio * ratio;
                    }
                }
                err_norm = std::sqrt(sq_sum / static_cast<double>(dim));
            }
            stats_out.last_wrms = err_norm;

            if (cfg.fixed_step || (!scale_bad && std::isfinite(err_norm) && err_norm <= 1.0)) {
                const double t_new = clipped ? next_obs : (t_cur + h);
                const double h_eff = clipped ? (next_obs - t_cur) : h;
                while (next_out_idx < n_outputs && t_schedule[next_out_idx] <= t_new) {
                    const double tq = t_schedule[next_out_idx];
                    double *dst = traj_out + next_out_idx * dim;
                    if (tq == t_cur) {
                        std::memcpy(dst, y_c, dim * sizeof(double));
                    } else if (tq == t_new || !(h_eff > 0.0)) {
                        std::memcpy(dst, y_t, dim * sizeof(double));
                    } else {
                        const double theta = std::clamp((tq - t_cur) / h_eff, 0.0, 1.0);
                        const double one_m_th = 1.0 - theta;
                        for (std::size_t idx = 0u; idx < dim; ++idx) {
                            const double r1 = y_c[idx];
                            const double r2 = y_t[idx] - r1;
                            const double r3 = h_eff * k0_ptr[idx] - r2;
                            const double r4 = r2 - h_eff * k6_ptr[idx] - r3;
                            double r5 = 0.0;
                            for (int r = 0; r < 7; ++r) {
                                const double dj = tab.dense_d[r];
                                if (dj != 0.0) {
                                    const int kr_slot = (r == 0) ? k0_slot : ((r == 6) ? k6_slot : r);
                                    r5 += dj * k_buf[static_cast<std::size_t>(kr_slot) * dim + idx];
                                }
                            }
                            r5 *= h_eff;
                            dst[idx] = r1 + theta * (r2 + one_m_th * (r3 + theta * (r4 + one_m_th * r5)));
                        }
                    }
                    ++next_out_idx;
                }
                ++stats_out.accepted_steps;
                y_cur_slot = 1 - y_cur_slot;
                std::swap(k0_slot, k6_slot);
                f0_valid = true;

                if (cfg.fixed_step) {
                    t_cur = t_new;
                    h_acc = h_eff;
                    h_prop = cfg.initial_step;
                } else {
                    double factor = cfg.max_factor;
                    if (err_norm > 0.0) {
                        const double f_i = std::clamp(
                            cfg.safety * std::pow(err_norm, -0.2), cfg.min_factor, cfg.max_factor);
                        factor = f_i;
                        if (cfg.controller == StepController::PredictiveCapped && has_acc_history && !clipped) {
                            const double err_prev = std::max(1.0e-2, err_acc);
                            const double f_p = std::clamp(
                                cfg.safety * (h / h_acc) * std::pow(err_prev / (err_norm * err_norm), 0.2),
                                cfg.min_factor, cfg.max_factor);
                            factor = std::min(f_i, f_p);
                        } else if (cfg.controller == StepController::Pi && has_acc_history) {
                            const double err_prev = std::max(1.0e-4, err_acc);
                            factor = std::clamp(
                                cfg.safety * std::pow(err_norm, -0.14) * std::pow(err_prev, 0.08),
                                cfg.min_factor, cfg.max_factor);
                        }
                    }
                    if (prev_rejected) factor = std::min(factor, 1.0);
                    if (!clipped) {
                        h_prop = std::min(cfg.max_step, h * factor);
                        h_acc = h;
                        err_acc = err_norm;
                        has_acc_history = true;
                        prev_rejected = false;
                        t_cur += h;
                    } else {
                        if (h >= 0.5 * h_prop) {
                            h_prop = std::min(cfg.max_step, std::max(h_prop, h * factor));
                            prev_rejected = false;
                        }
                        t_cur = next_obs;
                    }
                }
            } else {
                ++stats_out.rejected_steps;
                double factor = cfg.reject_max_factor;
                if (!scale_bad && std::isfinite(err_norm) && err_norm > 0.0) {
                    factor = std::clamp(cfg.safety * std::pow(err_norm, -0.2), cfg.min_factor, cfg.reject_max_factor);
                }
                h_prop = h * factor;
                prev_rejected = true;
            }
        }

        stats_out.last_t = t_cur;
        stats_out.last_h = h_acc > 0.0 ? h_acc : h_prop;
        stats_out.next_output_idx = next_out_idx;
        stats_out.status = final_status;
        return final_status;
    } catch (...) {
        stats_out.status = MOSAIC_RESOURCE_EXHAUSTED;
        return MOSAIC_RESOURCE_EXHAUSTED;
    }
}

}  // namespace mosaic_ode::ast
