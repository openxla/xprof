/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "xprof/utils/html_utils.h"

#include <gtest/gtest.h>

namespace tensorflow {
namespace profiler {
namespace {

TEST(HtmlUtilsTest, EscapeHtmlEscapesMetacharacters) {
  EXPECT_EQ(EscapeHtml(""), "");
  EXPECT_EQ(EscapeHtml("plain_text-123"), "plain_text-123");
  EXPECT_EQ(EscapeHtml("&\"'<>"), "&amp;&quot;&#39;&lt;&gt;");
}

TEST(HtmlUtilsTest, AnchorElementEscapesHtmlAndAcceptsSafeUrls) {
  EXPECT_EQ(AnchorElement("https://example.com/a?x=1&y=\"<z>'\"", "<click>"),
            "<a href=\"https://example.com/a?x=1&amp;y=&quot;&lt;z&gt;&#39;"
            "&quot;\" target=\"_blank\">&lt;click&gt;</a>");
}

TEST(HtmlUtilsTest,
     AnchorElementWithNoopenerEscapesHtmlAndAddsRelNoopenerNoreferrer) {
  EXPECT_EQ(
      AnchorElementWithNoopener(
          "http://xprof.example/trace_viewer/s?a=1&b=\"<x>'\"", "<click & go>"),
      "<a href=\"http://xprof.example/trace_viewer/s?a=1&amp;b=&quot;&lt;"
      "x&gt;&#39;&quot;\" target=\"_blank\" rel=\"noopener noreferrer\">"
      "&lt;click &amp; go&gt;</a>");
  EXPECT_EQ(AnchorElementWithNoopener("HTTPS://xprof.example/trace", "open"),
            "<a href=\"HTTPS://xprof.example/trace\" target=\"_blank\" "
            "rel=\"noopener noreferrer\">open</a>");
  EXPECT_EQ(AnchorElementWithNoopener("?tool=trace_viewer&run=\"<x>'\"",
                                      "<link & open>"),
            "<a href=\"?tool=trace_viewer&amp;run=&quot;&lt;x&gt;&#39;&quot;\" "
            "target=\"_blank\" rel=\"noopener noreferrer\">"
            "&lt;link &amp; open&gt;</a>");
  EXPECT_EQ(AnchorElementWithNoopener("/trace_viewer/s?a=b:c", "rel"),
            "<a href=\"/trace_viewer/s?a=b:c\" target=\"_blank\" "
            "rel=\"noopener noreferrer\">rel</a>");
  EXPECT_EQ(AnchorElementWithNoopener("#section:1", "frag"),
            "<a href=\"#section:1\" target=\"_blank\" "
            "rel=\"noopener noreferrer\">frag</a>");
  EXPECT_EQ(AnchorElementWithNoopener("index.html", "plain"),
            "<a href=\"index.html\" target=\"_blank\" "
            "rel=\"noopener noreferrer\">plain</a>");
  EXPECT_EQ(AnchorElementWithNoopener("/", "root"),
            "<a href=\"/\" target=\"_blank\" "
            "rel=\"noopener noreferrer\">root</a>");
}

TEST(HtmlUtilsTest, RejectsUnsafeSchemesAndControlCharacters) {
  for (const char* unsafe_url : {
           "",
           "javascript:alert(1)",
           "JaVaScRiPt:alert(1)",
           "data:text/html,<script>alert(1)</script>",
           "vbscript:msgbox(1)",
           " javascript:alert(1)",
           "java\tscript:alert(1)",
           "java\nscript:alert(1)",
           "http://xprof.example/a\r\nb",
           " http://xprof.example/a",
           "http://xprof.example/a ",
           "http://xprof.example/a\x7f",
           "?tool=trace_viewer\r\n",
           "//evil.example/x",
           "/\\evil.example/x",
           "\\evil.example/x",
       }) {
    SCOPED_TRACE(unsafe_url);
    EXPECT_FALSE(IsSafeUrl(unsafe_url));
    EXPECT_EQ(AnchorElement(unsafe_url, "<link & text>"),
              "&lt;link &amp; text&gt;");
    EXPECT_EQ(AnchorElementWithNoopener(unsafe_url, "<link & text>"),
              "&lt;link &amp; text&gt;");
  }
}

}  // namespace
}  // namespace profiler
}  // namespace tensorflow
