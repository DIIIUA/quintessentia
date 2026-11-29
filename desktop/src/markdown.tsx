// Markdown for answers. Model output is untrusted text: it is parsed by `marked`, cleaned by
// DOMPurify (no scripts, no event handlers, no iframes), and links open in the system browser.
// While an answer streams, it is re-rendered at most ~8 times a second and code is not highlighted
// (highlighting is the expensive part); the final render highlights code once.
import { useEffect, useMemo, useRef, useState } from "react";
import { Marked } from "marked";
import DOMPurify from "dompurify";
import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import c from "highlight.js/lib/languages/c";
import cpp from "highlight.js/lib/languages/cpp";
import csharp from "highlight.js/lib/languages/csharp";
import css from "highlight.js/lib/languages/css";
import delphi from "highlight.js/lib/languages/delphi";
import go from "highlight.js/lib/languages/go";
import java from "highlight.js/lib/languages/java";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import kotlin from "highlight.js/lib/languages/kotlin";
import markdown from "highlight.js/lib/languages/markdown";
import powershell from "highlight.js/lib/languages/powershell";
import python from "highlight.js/lib/languages/python";
import rust from "highlight.js/lib/languages/rust";
import sql from "highlight.js/lib/languages/sql";
import typescript from "highlight.js/lib/languages/typescript";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";
import { openUrl } from "@tauri-apps/plugin-opener";
import { isNative } from "./native";

const LANGS = { bash, c, cpp, csharp, css, delphi, go, java, javascript, json, kotlin, markdown, powershell, python, rust, sql, typescript, xml, yaml };
for (const [name, def] of Object.entries(LANGS)) hljs.registerLanguage(name, def);
hljs.registerAliases(["sh", "shell", "zsh"], { languageName: "bash" });
hljs.registerAliases(["js", "jsx"], { languageName: "javascript" });
hljs.registerAliases(["ts", "tsx"], { languageName: "typescript" });
hljs.registerAliases(["py"], { languageName: "python" });
hljs.registerAliases(["html", "svg"], { languageName: "xml" });
hljs.registerAliases(["ps1", "ps"], { languageName: "powershell" });
hljs.registerAliases(["pas", "pascal", "dpr"], { languageName: "delphi" });
hljs.registerAliases(["cs"], { languageName: "csharp" });
hljs.registerAliases(["yml"], { languageName: "yaml" });
hljs.registerAliases(["kt"], { languageName: "kotlin" });

const escapeHtml = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function makeParser(highlight: boolean) {
  const m = new Marked({ gfm: true, breaks: true });
  m.use({
    renderer: {
      code({ text, lang }) {
        const language = (lang || "").trim().split(/\s/)[0].toLowerCase();
        let body = escapeHtml(text);
        if (highlight && language && hljs.getLanguage(language)) {
          try {
            body = hljs.highlight(text, { language, ignoreIllegals: true }).value;
          } catch {
            /* keep plain text */
          }
        }
        const label = language ? `<span class="code-lang">${escapeHtml(language)}</span>` : "";
        return `<div class="code-block"><div class="code-head">${label}<button class="code-copy" type="button">Copy</button></div><pre><code class="hljs">${body}</code></pre></div>`;
      },
    },
  });
  return m;
}

const fast = makeParser(false);
const full = makeParser(true);

export function renderMarkdown(text: string, highlight: boolean): string {
  const html = (highlight ? full : fast).parse(text, { async: false }) as string;
  return DOMPurify.sanitize(html, {
    ADD_ATTR: ["target"],
    // No images either: a remote <img> in model output would load a third-party URL silently.
    FORBID_TAGS: ["style", "iframe", "form", "input", "object", "embed", "img", "video", "audio", "source", "link", "meta"],
  });
}

/** Rendered Markdown. `streaming` = the text is still growing. */
export function Markdown({ text, streaming, copyLabel }: { text: string; streaming?: boolean; copyLabel: string }) {
  const [shown, setShown] = useState(text);
  const timer = useRef<number | undefined>(undefined);
  const box = useRef<HTMLDivElement>(null);

  // Throttle re-parsing while the answer streams; render the final text right away.
  useEffect(() => {
    if (!streaming) {
      window.clearTimeout(timer.current);
      timer.current = undefined;
      setShown(text);
      return;
    }
    if (timer.current === undefined) {
      timer.current = window.setTimeout(() => {
        timer.current = undefined;
        setShown(textRef.current);
      }, 120);
    }
  }, [text, streaming]);
  const textRef = useRef(text);
  textRef.current = text;

  const html = useMemo(() => renderMarkdown(shown, !streaming), [shown, streaming]);

  // Copy buttons on code blocks + links open outside the app.
  const onClick = async (e: React.MouseEvent) => {
    const el = e.target as HTMLElement;
    const copyBtn = el.closest(".code-copy");
    if (copyBtn) {
      const code = copyBtn.closest(".code-block")?.querySelector("code")?.textContent || "";
      try {
        await navigator.clipboard.writeText(code);
        copyBtn.textContent = "✓";
        window.setTimeout(() => (copyBtn.textContent = copyLabel), 1200);
      } catch {
        /* clipboard blocked */
      }
      return;
    }
    const a = el.closest("a") as HTMLAnchorElement | null;
    if (a?.href) {
      e.preventDefault();
      const href = a.getAttribute("href") || "";
      if (!/^https?:\/\//i.test(href)) return; // only web links leave the app
      if (isNative()) openUrl(href).catch(() => {});
      else window.open(href, "_blank", "noopener");
    }
  };

  // Localize the copy buttons rendered inside the HTML string.
  useEffect(() => {
    box.current?.querySelectorAll<HTMLButtonElement>(".code-copy").forEach((b) => (b.textContent = copyLabel));
  }, [html, copyLabel]);

  return <div ref={box} className="md" onClick={onClick} dangerouslySetInnerHTML={{ __html: html }} />;
}
