#include "MNNTestSuite.h"
#include "tokenizer/jinja.hpp"

class JinjaDefaultTest : public MNNTestCase {
    bool run(int precision) override {
        // Expected values follow Python Jinja2's default Undefined environment.
        const struct {
            const char* context;
            const char* expected;
            const char* booleanExpected;
        } cases[] = {
            {"{}", "fallback", "fallback"},
            {"{\"value\":null}", "None", "fallback"},
            {"{\"value\":false}", "False", "fallback"},
            {"{\"value\":0}", "0", "fallback"},
            {"{\"value\":\"\"}", "", "fallback"},
            {"{\"value\":[]}", "[]", "fallback"},
            {"{\"value\":{}}", "{}", "fallback"},
            {"{\"value\":\"text\"}", "text", "text"},
        };
        for (const auto& item : cases) {
            auto context = jinja::json::parse(item.context);
            MNNTEST_ASSERT(jinja::Template("{{ value | default('fallback') | string }}").render(context) == item.expected);
            MNNTEST_ASSERT(jinja::Template("{{ value | d('fallback') | string }}").render(context) == item.expected);
            MNNTEST_ASSERT(jinja::Template("{{ value | default('fallback', true) | string }}").render(context)
                           == item.booleanExpected);
            MNNTEST_ASSERT(jinja::Template("{{ value | default(boolean=true, default_value='fallback') | string }}")
                           .render(context) == item.booleanExpected);
        }
        auto context = jinja::json::object();
        context["obj"] = jinja::json::object();
        MNNTEST_ASSERT(jinja::Template("{{ missing | default }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ missing | string }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ 'a' ~ missing ~ 'b' }}").render(context) == "ab");
        MNNTEST_ASSERT(jinja::Template("{{ [missing] | string }}").render(context) == "[Undefined]");
        MNNTEST_ASSERT(jinja::Template("{{ obj.missing | default('fallback') }}").render(context) == "fallback");
        MNNTEST_ASSERT(jinja::Template("{{ obj.get('missing') | default('fallback') | string }}").render(context) == "None");
        const char* thinking = "{% set enable_thinking = enable_thinking | default(true) %}"
                               "{% if enable_thinking %}<think>{% endif %}";
        MNNTEST_ASSERT(jinja::Template(thinking).render(context) == "<think>");
        context["enable_thinking"] = false;
        MNNTEST_ASSERT(jinja::Template(thinking).render(context).empty());
        return true;
    }
};

MNNTestSuiteRegister(JinjaDefaultTest, "llm/jinja_default");

class JinjaAddGenerationPromptTest : public MNNTestCase {
    bool run(int precision) override {
        jinja::Template tpl(
            "{% if not add_generation_prompt is defined %}DEF{% elif add_generation_prompt %}TRUE{% else %}FALSE{% endif %}");
        auto msgs = jinja::json::array();
        auto m = jinja::json::object();
        m["role"] = "user";
        m["content"] = "hi";
        msgs.push_back(m);
        MNNTEST_ASSERT(tpl.apply_chat_template(msgs, false, jinja::json::array(), jinja::json::object()) == "FALSE");
        MNNTEST_ASSERT(tpl.apply_chat_template(msgs, true, jinja::json::array(), jinja::json::object()) == "TRUE");
        return true;
    }
};

MNNTestSuiteRegister(JinjaAddGenerationPromptTest, "llm/jinja_add_generation_prompt");


class JinjaTupleTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse("{\"role\":\"user\",\"content\":\"hello\"}");
        MNNTEST_ASSERT(jinja::Template("{{ () | length }}").render(context) == "0");
        MNNTEST_ASSERT(jinja::Template("{{ ('user',) | length }}").render(context) == "1");
        MNNTEST_ASSERT(jinja::Template("{{ ('system', 'user',) | length }}").render(context) == "2");
        MNNTEST_ASSERT(jinja::Template("{{ ('user') }}").render(context) == "user");
        MNNTEST_ASSERT(jinja::Template("{% if role in ('system', 'user') %}{{ content }}{% endif %}")
                           .render(context) == "hello");
        MNNTEST_ASSERT(jinja::Template("{% if role not in ('assistant', 'tool') %}{{ content }}{% endif %}")
                           .render(context) == "hello");
        MNNTEST_ASSERT(jinja::Template("{% if role in ('system', 'assistant') %}unexpected{% endif %}")
                           .render(context).empty());
        return true;
    }
};

MNNTestSuiteRegister(JinjaTupleTest, "llm/jinja_tuple");


class JinjaSetBlockTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::object();
        MNNTEST_ASSERT(jinja::Template("{% set x %}hello{% endset %}[{{ x }}]").render(context) == "[hello]");
        MNNTEST_ASSERT(jinja::Template("{% set x %}{% for i in [1, 2] %}{{ i }}{% endfor %}{% endset %}{{ x }}")
                           .render(context) == "12");
        return true;
    }
};

MNNTestSuiteRegister(JinjaSetBlockTest, "llm/jinja_set_block");

class JinjaLoopNeighborTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse(
            "{\"messages\":[{\"role\":\"user\"},{\"role\":\"tool\"},{\"role\":\"tool\"},{\"role\":\"user\"}]}");
        // Qwen3-Coder opens one user turn per run of tool results and closes it after the last one.
        const char* grouped = "{% for m in messages %}"
                              "{% if loop.previtem and loop.previtem.role != 'tool' %}<{% endif %}"
                              "{{ m.role }}"
                              "{% if not loop.last and loop.nextitem.role != 'tool' %}>{% endif %};"
                              "{% endfor %}";
        MNNTEST_ASSERT(jinja::Template(grouped).render(context) == "user;<tool;tool>;user;");
        const char* edges = "{% for m in messages %}"
                            "{% if loop.previtem is defined %}p{% endif %}"
                            "{% if loop.nextitem is defined %}n{% endif %};"
                            "{% endfor %}";
        MNNTEST_ASSERT(jinja::Template(edges).render(context) == "n;pn;pn;p;");
        const char* filtered = "{% for m in messages if m.role == 'tool' %}"
                               "{% if loop.previtem is defined %}{{ loop.previtem.role }}{% endif %}|"
                               "{% if loop.nextitem is defined %}{{ loop.nextitem.role }}{% endif %};"
                               "{% endfor %}";
        MNNTEST_ASSERT(jinja::Template(filtered).render(context) == "|tool;tool|;");
        return true;
    }
};

MNNTestSuiteRegister(JinjaLoopNeighborTest, "llm/jinja_loop_neighbors");

class JinjaFormatTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse(
            "{\"call\":{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"days\":3}}}");
        auto render = [&](const char* source) { return jinja::Template(source).render(context); };
        MNNTEST_ASSERT(render("{{ '%s' | format('Paris') }}") == "Paris");
        MNNTEST_ASSERT(render("{{ '%s=%d' | format('days', 3) }}|{{ '100%%' | format() }}") == "days=3|100%");
        MNNTEST_ASSERT(render("{{ '%s and %s' | format(true, none) }}") == "True and None");
        // "%d" of a float truncates like Python's "%d" % 3.7.
        auto floats = jinja::json::parse("{\"up\":3.7,\"down\":-2.5}");
        MNNTEST_ASSERT(jinja::Template("{{ '%d|%d' | format(up, down) }}").render(floats) == "3|-2");
        // Llama-4 renders tool call arguments this way.
        MNNTEST_ASSERT(render("{%- for param in call.arguments -%}"
                              "{{ param + '=\"' }}{{ '%s' | format(call.arguments[param]) }}{{ '\" ' }}"
                              "{%- endfor -%}") == "city=\"Paris\" days=\"3\" ");
        return true;
    }
};

MNNTestSuiteRegister(JinjaFormatTest, "llm/jinja_format");

class JinjaToJsonSeparatorsTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse("{\"tool\":{\"name\":\"get_weather\",\"required\":[\"city\",\"unit\"]}}");
        auto render = [&](const char* source) { return jinja::Template(source).render(context); };
        MNNTEST_ASSERT(render("{{ tool | tojson }}") == "{\"name\": \"get_weather\", \"required\": [\"city\", \"unit\"]}");
        // Kimi-K2 declares its tools with compact separators.
        MNNTEST_ASSERT(render("{{ tool | tojson(separators=(',', ':')) }}")
                       == "{\"name\":\"get_weather\",\"required\":[\"city\",\"unit\"]}");
        MNNTEST_ASSERT(render("{{ tool | tojson(separators=(';', '=')) }}")
                       == "{\"name\"=\"get_weather\";\"required\"=[\"city\";\"unit\"]}");
        MNNTEST_ASSERT(render("{{ [1, 2] | tojson(indent=2, separators=(',', ':')) }}") == "[\n  1,\n  2\n]");
        return true;
    }
};

MNNTestSuiteRegister(JinjaToJsonSeparatorsTest, "llm/jinja_tojson_separators");

class JinjaFirstLastTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"tool\",\"content\":\"20C\"}]}");
        MNNTEST_ASSERT(jinja::Template("{{ (messages | first).role }}").render(context) == "user");
        MNNTEST_ASSERT(jinja::Template("{{ (messages | last)['content'] }}").render(context) == "20C");
        MNNTEST_ASSERT(jinja::Template("{{ [1, 2, 3] | first }}{{ [1, 2, 3] | last }}").render(context) == "13");
        MNNTEST_ASSERT(jinja::Template("{% if [] | first is defined %}x{% endif %}").render(context).empty());
        // Unsloth's Mistral-Small-3.2 template checks the last message this way before placing the tools.
        MNNTEST_ASSERT(jinja::Template("{% if (messages | last)['role'] == 'tool' %}tool{% endif %}").render(context)
                       == "tool");
        return true;
    }
};

MNNTestSuiteRegister(JinjaFirstLastTest, "llm/jinja_first_last");

class JinjaStringSubscriptTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::parse(
            "{\"s\":\"abc\",\"w\":\"abcde\",\"empty\":\"\",\"arr\":[0,1,2,3],"
            "\"tool_call\":{\"id\":\"call_1\","
            "\"function\":{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}}}");
        // "hé世" and "😀a" using UTF-8 byte escapes for cross-compiler portability
        context["u"] = std::string("h\xC3\xA9\xE4\xB8\x96");
        context["e"] = std::string("\xF0\x9F\x98\x80" "a");
        context["bad"] = std::string("\xE4\xB8" "a");

        // Integer indexing (positive, negative, out-of-range, non-integer key)
        MNNTEST_ASSERT(jinja::Template("{{ s[0] }}").render(context) == "a");
        MNNTEST_ASSERT(jinja::Template("{{ s[-1] }}").render(context) == "c");
        MNNTEST_ASSERT(jinja::Template("{{ s[3] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ s[-4] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ s[3] | default('fallback') }}").render(context) == "fallback");
        MNNTEST_ASSERT(jinja::Template("{{ s['x'] }}").render(context).empty());

        // Slicing: basic, stepped, negative step, step 0, and out-of-bounds clamping
        MNNTEST_ASSERT(jinja::Template("{{ s[1:] }}").render(context) == "bc");
        MNNTEST_ASSERT(jinja::Template("{{ s[:-1] }}").render(context) == "ab");
        MNNTEST_ASSERT(jinja::Template("{{ s[::-1] }}").render(context) == "cba");
        MNNTEST_ASSERT(jinja::Template("{{ w[::2] }}").render(context) == "ace");
        MNNTEST_ASSERT(jinja::Template("{{ w[1:5:2] }}").render(context) == "bd");
        MNNTEST_ASSERT(jinja::Template("{{ w[::-2] }}").render(context) == "eca");
        MNNTEST_ASSERT(jinja::Template("{{ s[::0] }}").render(context) == "abc");
        MNNTEST_ASSERT(jinja::Template("{{ s[-10:10] }}").render(context) == "abc");
        MNNTEST_ASSERT(jinja::Template("{{ s[10:20] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ s[10::-1] }}").render(context) == "cba");
        MNNTEST_ASSERT(jinja::Template("{{ s[-10::-1] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ s[10:0:-1] }}").render(context) == "cb");

        // Multi-byte UTF-8 indexing/slicing/reversing and invalid UTF-8 safety
        MNNTEST_ASSERT(jinja::Template("{{ u[0] }}").render(context) == "h");
        MNNTEST_ASSERT(jinja::Template("{{ u[1] }}").render(context) == "\xC3\xA9");
        MNNTEST_ASSERT(jinja::Template("{{ u[-1] }}").render(context) == "\xE4\xB8\x96");
        MNNTEST_ASSERT(jinja::Template("{{ u[:-1] }}").render(context) == "h\xC3\xA9");
        MNNTEST_ASSERT(jinja::Template("{{ u[1:] }}").render(context) == "\xC3\xA9\xE4\xB8\x96");
        MNNTEST_ASSERT(jinja::Template("{{ u[::-1] }}").render(context) == "\xE4\xB8\x96\xC3\xA9" "h");
        MNNTEST_ASSERT(jinja::Template("{{ e[0] }}").render(context) == "\xF0\x9F\x98\x80");
        MNNTEST_ASSERT(jinja::Template("{{ e[::-1] }}").render(context) == "a\xF0\x9F\x98\x80");
        MNNTEST_ASSERT(jinja::Template("{{ bad[-1] }}").render(context) == "a");
        MNNTEST_ASSERT(jinja::Template("{{ bad[:-1] }}").render(context) == "\xE4\xB8");

        // Empty string
        MNNTEST_ASSERT(jinja::Template("{{ empty[0] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ empty[-1] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ empty[:] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ empty[:-1] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ empty[::-1] }}").render(context).empty());

        // Array indexing/slicing regression checks (including negative-step clamping)
        MNNTEST_ASSERT(jinja::Template("{{ arr[0] }}").render(context) == "0");
        MNNTEST_ASSERT(jinja::Template("{{ arr[-1] }}").render(context) == "3");
        MNNTEST_ASSERT(jinja::Template("{{ arr[5] }}").render(context).empty());
        MNNTEST_ASSERT(jinja::Template("{{ arr[1:-1] | string }}").render(context) == "[1, 2]");
        MNNTEST_ASSERT(jinja::Template("{{ arr[::-1] | string }}").render(context) == "[3, 2, 1, 0]");
        MNNTEST_ASSERT(jinja::Template("{{ arr[10::-1] | string }}").render(context) == "[3, 2, 1, 0]");
        MNNTEST_ASSERT(jinja::Template("{{ arr[-10::-1] | string }}").render(context) == "[]");

        // Mistral/Ministral tool-call pattern
        const char* mistral = "{%- set out = tool_call.function|tojson %}"
                              "{{- out[:-1] }}, \"id\": \"{{ tool_call.id }}\"}";
        MNNTEST_ASSERT(jinja::Template(mistral).render(context)
                       == "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"call_1\"}");
        return true;
    }
};

MNNTestSuiteRegister(JinjaStringSubscriptTest, "llm/jinja_string_subscript");
