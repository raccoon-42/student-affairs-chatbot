/* ---------- answer rendering ----------
 * Shared by the chat (app.js) and the eval review page (review.js), so a
 * reviewed answer looks exactly as a student saw it: markdown, citation
 * chips and their hover card. Loaded before either script. */

/* Minimal markdown for bot answers: HTML is escaped first, then bold,
 * italic, inline code, list markers and links are converted — safe against
 * anything the model (or the data) emits. Newlines survive via the
 * bubble's pre-wrap. */
function renderMarkdown(text) {
  return linkify(text
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/^#{1,4} (.+)$/gm, "<strong>$1</strong>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|\s)\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/`([^`\n]+)`/g, "<code>$1</code>")
    // a list line is its own box with a hanging indent: when it wraps (a
    // long line, or the citation chip pushed to the next line) the rest
    // lines up under the text, not under the bullet. An indented one is a
    // sub-item, a step further in; before, it showed as a bare "- " line
    .replace(/^[ \t]+[-*] (.*)$/gm, '<span class="list-item sub"><span class="bullet">◦</span>$1</span>')
    .replace(/^[-*] (.*)$/gm, '<span class="list-item"><span class="bullet">•</span>$1</span>'));
}

/* [page name](https://…) becomes a link named after the page it opens, and
 * a bare https://… becomes a link too. http(s) only, so a javascript: or
 * data: href can't get in; < > were escaped above and " is never matched.
 * Citation markers like [3] have no (url) after them, so chips are safe. */
function linkify(html) {
  const link = (url, text) =>
    `<a class="answer-link" href="${url}" target="_blank" rel="noopener">${text}</a>`;
  return html
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)<"]+)\)/g, (_, text, url) => link(url, text))
    // not inside an href or an anchor written above: those follow " or >
    .replace(/(^|[\s(])(https?:\/\/[^\s<)"]+?)([.,;:!?]*)(?=$|[\s)<])/gm,
             (_, lead, url, tail) => lead + link(url, url) + tail);
}

function escapeAttr(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll('"', "&quot;").replaceAll("<", "&lt;");
}

function chipHTML(source) {
  // the document's own title tells sources apart; hostname is the legacy
  // fallback for messages stored before titles existed
  let host = "";
  if (source.url) {
    try { host = new URL(source.url).hostname.replace(/^www\./, ""); } catch {}
  }
  const label = escapeAttr(source.title || host || source.type);
  // the hover card reads these; the excerpt is the cited chunk's text
  const data = ` data-host="${escapeAttr(host)}" data-title="${escapeAttr(source.title || source.type)}"` +
               ` data-text="${escapeAttr(source.label || "")}"`;
  // only render a link for http(s) URLs — a javascript:/data: scheme in the
  // href would execute on click; fall back to a plain chip otherwise
  let safeUrl = "";
  try {
    const parsed = new URL(source.url);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") safeUrl = source.url;
  } catch { /* not a valid URL — leave it as a non-link chip */ }
  if (!safeUrl) return `<span class="source-chip"${data}>${label}</span>`;
  // URLs from the scraper are already percent-encoded — re-encoding 404s
  // them; only neutralize characters that could break the attribute
  const href = safeUrl.replaceAll('"', "%22").replaceAll("<", "%3C");
  return `<a class="source-chip" href="${href}" target="_blank" rel="noopener"${data}>${label}</a>`;
}

/* ---------- citation hover card ----------
 * One shared card, repositioned to whichever chip is hovered. */
const chipCard = document.createElement("div");
chipCard.id = "chip-card";
chipCard.hidden = true;
document.body.appendChild(chipCard);

const GLOBE_ICON = '<svg viewBox="0 0 24 24" width="14" height="14"><circle cx="12" cy="12" r="9" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M3 12h18M12 3c2.5 2.4 4 5.5 4 9s-1.5 6.6-4 9c-2.5-2.4-4-5.5-4-9s1.5-6.6 4-9z" fill="none" stroke="currentColor" stroke-width="1.8"/></svg>';

function showChipCard(chip) {
  chipCard.replaceChildren();
  if (chip.dataset.host) {
    const host = document.createElement("div");
    host.className = "chip-card-host";
    host.innerHTML = `${GLOBE_ICON}<span></span>`;
    host.querySelector("span").textContent = chip.dataset.host;
    chipCard.appendChild(host);
  }
  const title = document.createElement("div");
  title.className = "chip-card-title";
  title.textContent = chip.dataset.title;
  chipCard.appendChild(title);
  if (chip.dataset.text) {
    const text = document.createElement("div");
    text.className = "chip-card-text";
    text.textContent = chip.dataset.text;
    chipCard.appendChild(text);
  }
  chipCard.hidden = false;
  const rect = chip.getBoundingClientRect();
  const card = chipCard.getBoundingClientRect();
  let left = Math.min(rect.left, window.innerWidth - card.width - 12);
  let top = rect.bottom + 8;
  if (top + card.height > window.innerHeight - 8) top = rect.top - card.height - 8;
  chipCard.style.left = `${Math.max(8, left)}px`;
  chipCard.style.top = `${Math.max(8, top)}px`;
}

/* a source's chip shows once per paragraph or list, not once per answer:
 * a second list citing the same source looked uncited. A blank line starts
 * a new block, except before a list item: a list stays with the line that
 * introduces it. */
function withCitations(html, sources) {
  if (!sources?.length) return html;
  let seen = new Set(), gap = false;
  return html.split("\n").map(line => {
    if (!line.trim()) { gap = true; return line; }
    if (gap && !line.startsWith('<span class="list-item')) seen = new Set();
    gap = false;
    return line.replace(/( ?)\[(\d+)\]/g, (marker, space, n) => {
      const source = sources[Number(n) - 1];
      if (!source) return marker;
      // identity is label + link: calendar chips all say "Akademik takvim"
      // but different years link different PDFs — those are NOT duplicates
      const key = `${source.title || source.type}|${source.url || ""}`;
      if (seen.has(key)) return "";
      seen.add(key);
      return space + chipHTML(source);
    });
  }).join("\n");
}

/* a source several lines of a list cite shows its chip once, on the ":"
 * line that introduces the list: the model marks each line, and with
 * repeats dropped the one chip sat on the first item as if it backed only
 * that line. A source only one line cites keeps its chip on that line.
 * Display only: the stored answer keeps its markers. */
function liftListCitations(text) {
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i++) {
    // a bold lead ("**Kadro:**") ends in "**", not ":"
    if (!/:\**\s*$/.test(lines[i]) || /^[-*] /.test(lines[i])) continue;
    let j = i + 1;
    while (j < lines.length && !lines[j].trim()) j++;
    const items = [];
    for (; j < lines.length && /^[-*] /.test(lines[j]); j++) items.push(j);
    if (items.length < 2) continue;
    const count = {};
    for (const k of items)
      for (const cite of new Set(lines[k].match(/\[\d+\]/g))) count[cite] = (count[cite] || 0) + 1;
    const shared = Object.keys(count).filter(cite => count[cite] > 1);
    if (!shared.length) continue;
    // a run at a time: "[14][15]" minus [14] keeps the space before [15]
    for (const k of items) lines[k] = lines[k].replace(/( ?)((?:\[\d+\])+)/g, (run, space, cites) => {
      const kept = cites.match(/\[\d+\]/g).filter(cite => !shared.includes(cite)).join("");
      return kept ? space + kept : "";
    });
    lines[i] = `${lines[i].trimEnd()} ${shared.join("")}`;  // after the ":", so it never dangles
  }
  return lines.join("\n");
}

function setBubbleText(el, role, text, sources) {
  // chips come with the sources, in the final pass; the lift waits for them
  if (role === "bot") {
    const shown = sources?.length ? liftListCitations(text) : text;
    el.innerHTML = withCitations(renderMarkdown(shown), sources);
  } else el.textContent = text;
}
