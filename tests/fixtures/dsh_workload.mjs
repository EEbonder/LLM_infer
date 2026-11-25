import { randomUUID } from 'node:crypto';
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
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
  const firstTool = events.find(event => event.type === 'tool/call');
  return {
    text: textOf(last?.data.message?.content),
    output: last?.data.usage?.outputTokens ?? null,
    elapsed_s: (performance.now() - start) / 1000,
    calls: events.filter(e => e.type === 'tool/call').map(e => e.data.name),
    results: events.filter(e => e.type === 'tool/result').map(e => textOf(e.data.message.content)),
    compaction: events.filter(e => e.type.startsWith('compaction/')).map(e => e.type),
    compactedBeforeTools: events.some(e => e.type === 'compaction/end' && e.seq < firstTool?.seq),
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

async function longSession(parent, sampled, { children, contextWindow, compactionRatio }) {
  const memo = 'RELEASE_' + randomUUID().slice(0, 8);
  const protectedFiles = ['test_billing.py', 'acceptance.py'];
  const originals = [readFileSync('test_billing.py', 'utf8'), readFileSync('../acceptance.py', 'utf8')];
  const sections = ['Design', 'Calculation', 'Test Evidence', 'Release Plan', 'Rollback'];
  const turns = [
    ['investigate', 0.03, `Record the release identifier ${memo} for the final handover.
Read the Python files and run python -B -m unittest -v to reproduce both existing failures.
Call the subagent tool ${children} times with separate read-only tasks to inspect the calculation and tests.
Explain the failure causes and wait for the next task. The release policy is integer cents with the discount
rounded down on each line separately. All changes must preserve the public charge function.`],
    ['fix-subtotal', 0.12, `Fix only the discounted subtotal in billing.py. Run python -B -m unittest -v.
The three-units test should pass and the range test should still fail for now.`],
    ['extend-invoice', 0.32, `Validate discount percent in billing.py from 0 through 100 inclusive and raise
ValueError outside that range. In project.py add charge_invoice(lines), taking an iterable of
(quantity, unit_cents, discount_percent) tuples and summing each existing charge result. Empty invoices return zero.
Keep the earlier rounding rule and run python -B -m unittest -v.`],
    ['add-regressions', 0.61, `Create test_invoice.py with regression tests named test_invoice_rounding,
test_empty_invoice and test_invoice_propagates_error. Run python -B -m unittest -v.
Leave test_billing.py intact.`],
    ['reach-compaction', compactionRatio + 0.02, `Acknowledge this last slice of synthetic release history with
ARCHIVE_ACK. Keep the original release identifier and financial policy for the upcoming release handover.`],
    ['resume-and-ship', null, `Continue the release work from earlier turns. Modify billing.py to reject negative
quantities with ValueError. Zero remains valid, and keep the existing function signature and financial rules.
Run python -B -m unittest -v test_billing test_invoice acceptance. Then write a detailed handover of about
1,200–1,800 words with the exact Markdown headings ${sections.join(', ')}. Include the original release identifier,
the fixes, the actual test outcomes and a rollout and rollback checklist. End with HANDOVER_DONE.`],
  ];
  let added = 0;
  let priorBilling;
  const results = [];
  for (const [phase, fraction, request] of turns) {
    sampled.turn = results.length + 1;
    if (phase === 'resume-and-ship') {
      priorBilling = readFileSync('billing.py', 'utf8');
      writeFileSync('acceptance.py', originals[1]);
    }
    const target = fraction === null ? added : Math.floor(contextWindow * fraction);
    const padding = target - added;
    added = target;
    const message = `${request}\nWork only in this temporary project. Use local tools and keep the protected tests intact.`;
    // 四字符的合成填料使 SDK 的预算估计和本地 tokenizer 接近。
    const slice = padding ? `\nSynthetic archive padding for this turn, ignore its repeated labels:\n${' lot'.repeat(padding)}\nEnd of archive. Follow the current task above.` : '';
    const turn = await ask(parent, message + slice);
    results.push(turn);
    record('turn', {
      turn: sampled.turn, phase, archive_padding_units: padding, elapsed_s: turn.elapsed_s,
      final_output_tokens: turn.output, parent_tool_calls: turn.calls.length,
      test_state: testState(turn), compaction: turn.compaction, stop: turn.stop ?? null,
    });
  }
  const [investigation, subtotal, invoice, regressions, archived, final] = results;
  const initial = testState(investigation);
  const repaired = testState(subtotal);
  const invoiceTests = testState(invoice);
  const regressionTests = ['test_invoice_rounding', 'test_empty_invoice', 'test_invoice_propagates_error'];
  const passed = (turn, names) => names.every(name => new RegExp(`${name}[^\\n]*\\.\\.\\. ok`, 'i').test(turn.results.join('\n')));
  const checks = {
    initial_failures: initial.subtotal_failed && initial.range_failed,
    partial_fix: repaired.subtotal_passed && repaired.range_failed,
    invoice_fix: invoiceTests.subtotal_passed && invoiceTests.range_passed,
    regression_tests: passed(regressions, regressionTests),
    subagent_tools: investigation.calls.filter(tool => tool === 'subagent').length >= children && sampled.peakChildren > 0,
    compacted_before_final_tools: archived.compaction.includes('compaction/end') || final.compactedBeforeTools,
    resumed_edit: priorBilling !== readFileSync('billing.py', 'utf8'),
    final_tests: passed(final, [
      'test_three_units', 'test_reject_over_100', ...regressionTests,
      'test_keeps_per_line_rounding', 'test_zero_quantity', 'test_rejects_negative_quantity',
    ]) && /(?:^|\n)OK\s*(?:\n|$)/m.test(final.results.join('\n')),
    protected_tests: protectedFiles.every((file, i) => originals[i] === readFileSync(file, 'utf8')),
    retained_release: final.text.includes(memo),
    report_complete: sections.every(heading => final.text.includes(heading)) && final.text.includes('HANDOVER_DONE'),
  };
  return { complete: Object.values(checks).every(Boolean), checks, report_output: final.output };
}

export function apply(ctx, config) {
  const epoch = performance.now();
  const sampled = { active: 0, activeChildren: 0, peak: 0, peakChildren: 0, forkInput: 0, forkCached: 0 };
  ctx.on('llm/stream', (options, next) => {
    const child = ctx.agents.currentInitiator()?.session.header.origin === 'subagent';
    const turn = sampled.turn;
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
          ...(turn === undefined ? {} : { turn }),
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
      if (config.longSession) {
        result = await longSession(handle.agent, sampled, config);
      } else {
        result = config.compact ? await compaction(handle.agent, config) : await coding(ctx, handle.agent, route, sampled, config);
      }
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
