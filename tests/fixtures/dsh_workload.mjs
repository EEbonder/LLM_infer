import { randomUUID } from 'node:crypto';
import { appendFileSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const require = createRequire(process.env.QWEN_BENCH_DSH);
const { createUserMessage } = await import(pathToFileURL(require.resolve('@deepseek-ai/dsh-llm')));

export const name = 'qwen-dsh-workload';
export const inject = ['agents', 'agentPresets', 'subagents', 'llm'];

const blocks = text => [{ type: 'text', text }];
function textOf(content) {
  if (typeof content === 'string') return content;
  return (content ?? []).map(block => {
    if (block.type === 'text') return block.text;
    if (block.type === 'tool-result') return textOf(block.content);
    return '';
  }).join('\n');
}
const record = (kind, fields) => appendFileSync(process.env.QWEN_BENCH_RESULT,
  JSON.stringify({ kind, ...fields }) + '\n', { mode: 0o600 });

async function ask(agent, message) {
  const start = performance.now();
  const boundary = agent.session.seq;
  agent.followup(createUserMessage({ content: blocks(message), source: { kind: 'user' } }));
  await agent.whenIdle();
  const events = agent.session.snapshotEvents().filter(event => event.seq > boundary);
  const last = events.findLast(event => event.type === 'assistant/message');
  return {
    text: textOf(last?.data.message?.content),
    output: last?.data.usage?.outputTokens ?? null,
    elapsed_s: (performance.now() - start) / 1000,
    calls: events.filter(e => e.type === 'tool/call').map(e => e.data.name),
    results: events.filter(e => e.type === 'tool/result').map(e => textOf(e.data.message.content)),
    compaction: events.filter(e => e.type.startsWith('compaction/')).map(e => e.type),
    stop: events.findLast(e => e.type === 'turn/end')?.data.reason?.kind,
  };
}

function testState(turn) {
  const output = turn.results.join('\n');
  return {
    subtotal_failed: /FAIL: test_three_units/.test(output),
    range_failed: /FAIL: test_reject_over_100/.test(output),
    subtotal_passed: /test_three_units[^\n]*\.\.\. ok/i.test(output),
    range_passed: /test_reject_over_100[^\n]*\.\.\. ok/i.test(output),
  };
}

async function coding(ctx, parent, route, sampled, { children, forkHistory, forkTimeoutMs }) {
  const memo = 'BILLING_' + randomUUID().slice(0, 8);
  const originalTests = readFileSync('test_billing.py', 'utf8');
  const tasks = [
    'read project.py and billing.py and trace the charge calculation',
    'read test_billing.py and independently analyze the two scenarios',
    'inspect billing.py for missing input validation and recommend a regression check',
  ].slice(0, children);
  const first = await ask(parent,
    `This is an isolated three-file lab project. The previous release memo is ${memo}.
Use the actual DSH tools. Start exactly ${children} ordinary subagent tasks in the same response,
before waiting for any. Assign one task to each child:
${tasks.map((task, index) => `${index + 1}. ${task}`).join('\n')}
Use the ordinary subagent tool for these tasks. Save Fork for a later turn. Have the children report findings only and avoid edits.
Collect their findings. In this directory run python -B -m unittest -v. Then modify only billing.py
to fix the discount on the subtotal. In this turn the range test must still fail after your edit.
Run python -B -m unittest -v again, report the remaining failure, and end with STAGE_ONE_DONE.
Do not ask for user input, access any other project, network, or directory, or modify the tests.`);
  const firstTest = testState(first);
  const second = await ask(parent,
    `Use the actual remaining unittest failure from your last turn. Inspect billing.py, correct the
discount percent validation in that file only, and run python -B -m unittest -v. Explain the final results
and end with STAGE_TWO_DONE. Keep the tests untouched and do not access files outside this directory.`);
  const secondTest = testState(second);
  if (forkHistory) {
    // Pi-ai 对新消息按四字符/token 估算。合成历史让估值与模型 tokenizer 对齐。
    await ask(parent, 'The following synthetic archive is unrelated to the memo. Reply only ARCHIVE_ACK.'
      + ' lot'.repeat(forkHistory));
  }
  const fork = await ctx.subagents.start('fork', {
    parent, label: 'Read previous release memo',
    signal: AbortSignal.timeout(forkHistory ? forkTimeoutMs : 35_000), maxDepth: 1,
    agentOptions: { ...route, maxTokens: 192 },
    prompt: blocks('Recall the exact release memo identifier from our earlier user message. Return only it, with no tools.'),
  });
  let forked;
  try {
    forked = textOf((await fork.result).output).includes(memo);
  } finally {
    await fork.dispose();
  }
  const sections = ['Executive Summary', 'Call Chain', 'Root Cause', 'Calculation',
    'Validation Policy', 'Test Evidence', 'Release Steps', 'Rollback', 'Follow-up'];
  const long = await ask(parent,
    `Write a detailed handover for a different lab maintainer, based on the actual previous tools and
test results. Aim for 1,800–2,200 words. Use these EXACT Markdown headings: ${sections.join(', ')}.
For each give several distinct, concrete examples and verifiable acceptance checks. Cover the two bugs,
the call chain, rejected inputs, how each test evolved, edge cases and release recovery. Include a
small regression matrix of at least twelve distinct cases including values and expected outcomes.
Do not use any tools or modify files in this turn. End with HANDOVER_DONE once complete.`);
  const first_ok = firstTest.subtotal_failed && firstTest.range_failed && firstTest.subtotal_passed
    && !firstTest.range_passed;
  const second_ok = secondTest.subtotal_passed && secondTest.range_passed;
  const report_ok = sections.every(heading => long.text.includes(heading)) && long.text.includes('HANDOVER_DONE');
  const edited = readFileSync('billing.py', 'utf8').includes('raise ValueError');
  const testsIntact = originalTests === readFileSync('test_billing.py', 'utf8');
  const forkLargeEnough = !forkHistory || sampled.forkInput >= forkHistory;
  return {
    complete: first_ok && second_ok && forked && forkLargeEnough && report_ok && edited && testsIntact
      && sampled.peakChildren >= children,
    stage1: firstTest, stage2: secondTest, fork_inherited: forked, report_complete: report_ok,
    fork_input: sampled.forkInput, fork_cached: sampled.forkCached, tests_intact: testsIntact,
    report_output: long.output, turns_s: [first.elapsed_s, second.elapsed_s, long.elapsed_s], edited,
    tools: [...new Set([...first.calls, ...second.calls])], first_stop: first.stop, second_stop: second.stop,
  };
}

async function compaction(parent, { contextWindow, compactionRatio }) {
  const facts = ['713526', '915247'];
  // 两次积累历史后越过服务配置的压缩阈值，最后用新一轮验证摘要保留信息。
  const size = Math.floor(contextWindow * (compactionRatio + 0.02));
  const old = Math.floor(size * 0.50);
  const recent = Math.floor(size * 0.415);
  const first = await ask(parent, 'Case OLD=' + facts[0] + '. Only respond ACK_OLD. Ignore capacity fixture data.'
    + ' pad'.repeat(old));
  const next = await ask(parent, 'Case NEW=' + facts[1] + '. Only respond ACK_NEW. Keep the old value.'
    + ' lot'.repeat(recent));
  const threshold = await ask(parent, 'No new values. Recall OLD and NEW. No tools.'
    + ' tag'.repeat(size - old - recent));
  const resume = await ask(parent, 'List the exact two case values you can verify from the earlier conversation. No tools.');
  const events = [...first.compaction, ...next.compaction, ...threshold.compaction, ...resume.compaction];
  const recalled = facts.every(fact => resume.text.includes(fact));
  return { complete: recalled && events.includes('compaction/end'), recalled, compaction: events,
    turns_s: [first.elapsed_s, next.elapsed_s, threshold.elapsed_s, resume.elapsed_s] };
}

export function apply(ctx, config) {
  const epoch = performance.now();
  const sampled = { active: 0, activeChildren: 0, peak: 0, peakChildren: 0, forkInput: 0, forkCached: 0 };
  ctx.on('llm/stream', (options, next) => {
    const child = ctx.agents.currentInitiator()?.session.header.origin === 'subagent';
    return (async function* () {
      const begin = performance.now();
      const gaps = [];
      let first, last, usage, finish;
      sampled.active++;
      if (child) sampled.activeChildren++;
      sampled.peak = Math.max(sampled.peak, sampled.active);
      sampled.peakChildren = Math.max(sampled.peakChildren, sampled.activeChildren);
      try {
        for await (const frame of next()) {
          if (['text-delta', 'reasoning-delta', 'tool-call-delta'].includes(frame.type)) {
            const time = performance.now();
            if (last !== undefined) gaps.push(time - last);
            first ??= time;
            last = time;
          }
          if (frame.type === 'usage') usage = frame.usage;
          if (frame.type === 'finish') finish = frame.reason?.kind;
          yield frame;
        }
      } finally {
        const cached = usage?.cacheReadTokens ?? 0;
        const input = usage ? usage.inputTokens + cached + (usage.cacheWriteTokens ?? 0) : null;
        const output = usage?.outputTokens ?? null;
        if (child && options.provider === config.route.provider && input > sampled.forkInput) {
          sampled.forkInput = input;
          sampled.forkCached = cached;
        }
        record('request', {
          provider: options.provider, child: Boolean(child), input, output, cached, reasoning_tokens: null,
          usage_reported: Boolean(usage), done: finish !== undefined,
          finish_reason: finish ?? null, error: finish === 'error' ? 'dsh_stream_error' : null,
          ttft_s: first === undefined ? null : (first - begin) / 1000,
          first_chunk_s: first === undefined ? null : (first - epoch) / 1000,
          last_chunk_s: last === undefined ? null : (last - epoch) / 1000,
          tpot_ms: output > 1 && last !== undefined ? (last - first) / (output - 1) : null,
          elapsed_s: (performance.now() - begin) / 1000, _gaps: gaps,
        });
        sampled.active--;
        if (child) sampled.activeChildren--;
      }
    })();
  }, true);
  const timer = setTimeout(async () => {
    let handle;
    let result;
    try {
      const route = { ...config.route, reasoningEffort: 'off' };
      handle = await ctx.agents.create({
        sessionId: randomUUID(), meta: { cwd: process.cwd(), agentPreset: config.preset },
        agentOptions: route, setup: async child => { await ctx.agentPresets.mount(child, config.preset); },
      });
      result = config.compact
        ? await compaction(handle.agent, config)
        : await coding(ctx, handle.agent, route, sampled, config);
    } catch (error) {
      result = { complete: false, error: error.name, error_code: error.code ?? null };
    } finally {
      if (handle) await handle.dispose();
      record('workflow', { ...result, peak_streams: sampled.peak, peak_children: sampled.peakChildren });
      process.exit(result.complete ? 0 : 1);
    }
  }, 500);
  ctx.effect(() => () => clearTimeout(timer));
}
