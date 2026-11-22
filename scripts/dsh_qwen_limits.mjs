import { appendFileSync } from 'node:fs';

export const name = 'qwen-subagent-guard';
export const inject = ['agents', 'llm'];

function subagent(agent) {
  return agent?.session.header.origin === 'subagent';
}

export function apply(ctx, config) {
  const registry = ctx.agents[Symbol.for('cordis.original')] ?? ctx.agents;
  const slots = new Map();
  let tracePath = process.env.QWEN_DSH_TRACE;
  const allowed = new Set(config.routes.map(({ provider, model }) => `${provider}/${model}`));

  function trace(event, fields) {
    if (!tracePath) return;
    try {
      appendFileSync(tracePath, JSON.stringify({ event, ms: Date.now(), ...fields }) + '\n', { mode: 0o600 });
    } catch {
      tracePath = undefined;
      ctx.logger.warn('Qwen 验收跟踪文件无法写入，跟踪已关闭。');
    }
  }

  function checkRoute(route) {
    if (!allowed.has(`${route?.provider}/${route?.model}`)) {
      throw new Error(`子 Agent 仅允许 ${config.label ?? 'Qwen 本地 256K'} 路由，请检查服务状态和委派工具配置。`);
    }
  }

  function reserve(id, parent, depth) {
    if (depth > config.maxDepth) {
      throw new Error(`子 Agent 派生深度 ${depth} 超过上限 ${config.maxDepth}。`);
    }
    if (slots.has(id) || slots.size >= config.maxActiveSubagents) {
      trace('child-rejected', { agent: id, parent: parent?.id, active: slots.size });
      throw new Error(`活动子 Agent 已达上限 ${config.maxActiveSubagents}，请先等待或结束已有任务。`);
    }
    const slot = {};
    slots.set(id, slot);
    trace('child-start', { agent: id, parent: parent?.id, depth, active: slots.size });
    return () => {
      if (slots.get(id) !== slot) return;
      slots.delete(id);
      trace('child-release', { agent: id, parent: parent?.id, active: slots.size });
    };
  }

  for (const method of ['create', 'resume']) {
    const original = registry[method];
    registry[method] = async function (options) {
      const id = options.sessionId ?? options.resumeSessionId;
      const parent = options.parentAgent;
      let childOptions = options.agentOptions;
      let release;
      try {
        if (parent || options.meta?.origin === 'subagent') {
          const depth = Math.max(options.meta?.delegationDepth ?? 1,
            (parent?.session.header.delegationDepth ?? 0) + 1);
          if (childOptions?.provider) checkRoute(childOptions);
          // 普通 Spawn 使用同一模型的短窗口 provider。DSH 会在切换 provider 时清空原强度。
          const parentRoute = parent?.session.requestHeader()?.config ?? parent?.options;
          if (childOptions?.provider && childOptions.reasoningEffort === undefined && parentRoute &&
              allowed.has(`${parentRoute.provider}/${parentRoute.model}`) &&
              childOptions.model === parentRoute.model && parentRoute.reasoningEffort !== undefined) {
            childOptions = { ...childOptions, reasoningEffort: parentRoute.reasoningEffort };
          }
          release = reserve(id, parent, depth);
        }
        const setup = (childCtx, agent) => {
          // 直接从 TUI 恢复的子会话也在发布前申请名额。
          if (subagent(agent)) {
            release ??= reserve(agent.id, parent, agent.session.header.delegationDepth ?? 1);
          }
          if (release) childCtx.effect(() => release);
          return options.setup?.(childCtx, agent);
        };
        return await Reflect.apply(original, this, [{ ...options, agentOptions: childOptions, setup }]);
      } catch (error) {
        release?.();
        throw error;
      }
    };
    ctx.effect(() => () => { registry[method] = original; });
  }

  ctx.on('agent/request', async ({ agent }, next) => {
    const route = await next();
    if (subagent(agent)) checkRoute(route);
    trace('agent-request', { agent: agent.id, child: subagent(agent), provider: route.provider, model: route.model });
    return route;
  }, true);

  // 包括绕过普通轮次的辅助调用。检查最终请求，避免子任务切到云端。
  ctx.on('llm/stream', (options, next) => {
    const agent = ctx.agents.currentInitiator();
    if (subagent(agent)) checkRoute(options);
    if (!tracePath || !agent) return next();
    const fields = { agent: agent.id, child: subagent(agent), provider: options.provider, model: options.model };
    return (async function* () {
      let first = true;
      trace('stream-start', fields);
      try {
        for await (const chunk of next()) {
          if (first && ['text-delta', 'reasoning-delta', 'tool-call-delta'].includes(chunk.type)) {
            first = false;
            trace('stream-first', fields);
          }
          if (chunk.type === 'usage') trace('stream-usage', { ...fields, usage: chunk.usage });
          yield chunk;
        }
      } finally {
        trace('stream-end', fields);
      }
    })();
  }, true);
}
