// Reddit items -> social-stream rows, with the site Worker's own rules (webapp/worker/src/social_text.js of the lab, branch checkpoint1).
// A copy of redditRows() in webapp/worker/src/social_stream.js (same columns, same ticker / thread / claim rules). Research only, not trading advice.
// usage: node rows.mjs <lab worker src dir> <universe.json: {"syms": [...]}> <threads.json: {link_id: sym}> < items.jsonl > rows.jsonl
// each input line: {"kind": "posts"|"comments", "sub": "...", "d": {Arctic Shift item}}; the output's last line is {"_threads": {...}} (new one-ticker posts)
import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

const [src, uniPath, thrPath] = process.argv.slice(2);
const T = await import(pathToFileURL(path.join(src, "social_text.js")).href);
const { CONFIG } = await import(pathToFileURL(path.join(src, "social_rules.js")).href);
const GROUP = Object.fromEntries(CONFIG.reddit.subreddits.map((s) => [s.name, s.group]));
const U = new Set(JSON.parse(fs.readFileSync(uniPath, "utf8")).syms);
const threadSym = fs.existsSync(thrPath) ? JSON.parse(fs.readFileSync(thrPath, "utf8")) : {};
const now = Math.floor(Date.now() / 1000);
const items = [];
for await (const line of readline.createInterface({ input: process.stdin })) if (line.trim()) items.push(JSON.parse(line));
// posts first, so a comment of a post read in the same batch finds its thread
items.sort((a, b) => (a.kind === "posts" ? 0 : 1) - (b.kind === "posts" ? 0 : 1) || Number(a.d.created_utc) - Number(b.d.created_utc));
const newThreads = {};
const out = [];
for (const { kind, sub, d } of items) {
  const isPost = kind === "posts";
  const title = isPost ? d.title || "" : null;
  const body = isPost ? d.selftext || "" : d.body || "";
  const text = [title, body].filter(Boolean).join(" ");
  let tick = T.redditTickers(text, U), via = "text";
  if (!tick.length && !isPost && d.link_id && threadSym[d.link_id]) { tick = [threadSym[d.link_id]]; via = "thread"; }
  if (!tick.length) continue;
  const c = T.classify(body, title, isPost ? d.link_flair_text : null);
  const id = (isPost ? "t3_" : "t1_") + d.id;
  const author = d.author || "";
  const akey = await T.accountKey("reddit", author);
  const url = isPost ? `https://www.reddit.com/r/${sub}/comments/${d.id}/` : `https://www.reddit.com/r/${sub}/comments/${String(d.link_id || "").replace(/^t3_/, "")}/_/${d.id}/`;
  if (isPost && tick.length === 1) { threadSym[id] = tick[0]; newThreads[id] = [tick[0], Number(d.created_utc)]; }
  for (const sym of tick) {
    out.push(JSON.stringify({
      symbol: sym, t: Number(d.created_utc), source: "reddit", id, kind: isPost ? "post" : "comment", sub, grp: GROUP[sub] || "extra", author, akey,
      title: title || null, text: body, url, link_id: isPost ? id : d.link_id || null, parent_id: isPost ? null : d.parent_id || null,
      score: Number.isFinite(d.score) ? d.score : null, sentiment: null, tickers: tick.join(","), via,
      claims: T.claimsText(via === "thread" ? T.claimsFor(c, sym, []) : T.claimsFor(c, sym, tick.filter((x) => x !== sym))) || null,
      inside: c.inside ? 1 : 0, interesting: c.interesting.join(",") || null, ins: now,
    }));
  }
}
out.push(JSON.stringify({ _threads: newThreads }));
process.stdout.write(out.join("\n") + "\n");
