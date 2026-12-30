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

class JinjaCommentWhitespaceTest : public MNNTestCase {
    bool run(int precision) override {
        auto context = jinja::json::object();
        // lstrip_blocks and trim_blocks apply to comments as they do to {% %} tags.
        MNNTEST_ASSERT(jinja::Template("line1\n    {# note #}\n    line2").render(context) == "line1\n    line2");
        MNNTEST_ASSERT(jinja::Template("{# header #}\nbody").render(context) == "body");
        MNNTEST_ASSERT(jinja::Template("x {# inline #} y").render(context) == "x  y");
        MNNTEST_ASSERT(jinja::Template("a\n  {#- trimmed -#}\n  b").render(context) == "ab");
        return true;
    }
};

MNNTestSuiteRegister(JinjaCommentWhitespaceTest, "llm/jinja_comment_whitespace");
