"use strict";
const $ = (selector) => document.querySelector(selector);
const state = {run: null, queues: {}, tab: "reviews", caseId: null, roi: null, events: 0, evidence: new Map()};
const labels = {draft:"待启动",queued:"待运行",running:"运行中",paused:"已暂停",pausing:"正在暂停",
  stepping:"单步运行",inspecting:"本地取证中",blocked_config:"配置版本已变更",completed:"已完成",canceled:"已取消",failed:"失败"};
const tools = {predict_second_model:"第二模型",stability_probe:"稳定性探针",lesion_crop_probe:"ROI 裁剪",run_monet:"MONET 原始相似度",retrieve_medical_evidence:"MedRAG"};
const taskNames = {audit:"数据审计",split:"患者划分",embed:"提取特征",train:"训练分类头",calibrate:"校准模型",
  predict:"生成基础预测",riskfit:"训练风险与策略",build_corpus:"构建知识库",evaluate:"评估",phase3_inspect:"本地医学证据检查",phase3_index:"重建医学索引"};
function node(tag, text, attrs = {}) {
  const el = document.createElement(tag);
  if (text !== null) el.textContent = text;
  for (const [key,value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}
async function api(path, body, method = "POST") {
  const headers = {"Content-Type":"application/json"};
  if (body !== undefined) headers["Idempotency-Key"] = crypto.randomUUID();
  const res = await fetch(path, body === undefined ? {} : {method,headers,body:JSON.stringify(body)});
  const result = await res.json();
  if (!result.ok) throw Object.assign(Error(result.message || result.error_code),{code:result.error_code});
  return result.data;
}
function notice(text, error = false) {
  $("#notice").textContent = text;
  $("#notice").toggleAttribute("data-error", error);
}
function handle(fn) {
  return async event => {
    event?.preventDefault();
    try {await fn(event);} catch (error) {notice(error.message, true);}
  };
}
function route() {
  const sections = [...document.querySelectorAll("main > section")];
  const name = sections.some(s => "#" + s.id === location.hash) ? location.hash : "#workspace";
  sections.forEach(s => s.hidden = "#" + s.id !== name);
  document.querySelectorAll("nav a").forEach(a => {
    if (a.hash === name) a.setAttribute("aria-current","page"); else a.removeAttribute("aria-current");
  });
}
function runURL() { return "/api/runs/" + state.run.id; }
function score(value) {return value == null ? "—" : Number(value).toFixed(3);}
function renderTable() {
  const rows = state.queues[state.tab] || [];
  const body = $("#case-table");
  body.replaceChildren();
  if (!rows.length) { const row = node("tr",null); row.append(node("td","当前队列为空。",{colspan:5})); body.append(row); }
  for (const c of rows) {
    const row = node("tr",null);
    const first = node("td",null);
    const link = node("button", c.id.slice(0,12),{"aria-label":"打开病例 " + c.id});
    link.addEventListener("click",handle(async () => {
      state.caseId = c.id; state.roi = null; location.hash = "evidence"; await renderCase();
    }));
    first.append(link);
    row.append(first, node("td",score(c.p)), node("td",score(c.risk)),
      node("td",Object.keys(c.observations).map(key => tools[key]).join("、") || "尚未获取"),
      node("td",{reviews:"需额外复核",remaining:"本轮未入选额外复核",positive:"基础模型疑恶",
        unscored:"无法自动评估"}[state.tab]));
    body.append(row);
  }
  document.querySelectorAll("[data-queue]").forEach(btn => {
    btn.setAttribute("aria-selected", String(btn.dataset.queue === state.tab));
    const names = {reviews:"额外复核",remaining:"本轮未入选",positive:"基础疑恶",unscored:"无法自动评估"};
    const count = state.queues[btn.dataset.queue]?.length;
    btn.textContent = names[btn.dataset.queue] + (count === undefined ? "" : " " + count);
  });
}
function renderRun() {
  const run = state.run;
  if (!run) return;
  const isReal = run.mode === "real";
  $("#mode").textContent = isReal ? (run.dataset === "ddi" ? "REAL · DDI 本地" :
    run.phase === 4 ? (run.policy === "P4-strong-boundary" ? "REAL · Phase 4 冻结 R1 对照" : "REAL · Phase 4 本地工程") :
    run.phase === 3 ? "REAL · PAD Phase 3" : run.phase === 2 ? "REAL · PAD Phase 2" : "REAL · PAD-UFES-20") : "DEMO · 合成数据";
  $("#phase2-candidates").hidden = ![2,3,4].includes(run.phase);
  $("#mode").classList.toggle("real",isReal);
  $("#capacity").textContent = run.k;
  $("#budget").textContent = run.spent + " / " + run.budget;
  $("#status").textContent = run.sealed ? "已封存" : labels[run.status] || run.status;
  $("#run-id").textContent = run.id.slice(0,12) + (run.human_modified ? " · 人工分支" : "");
  const allowed = {start:["draft"],pause:["queued","running","stepping"],step:["paused"],resume:["paused"],
    cancel:["draft","queued","running","paused","stepping","pausing","inspecting"],seal:["completed"],evaluate:["completed"]};
  document.querySelectorAll("[data-operation]").forEach(btn => {
    const op = btn.dataset.operation;
    btn.disabled = !allowed[op].includes(run.status) || (op === "evaluate" ? !run.sealed || run.human_modified
      : run.sealed || run.superseded);
  });
  $("#branch-form").hidden = !state.caseId || run.status !== "paused" || run.superseded ||
    run.policy === "P4-strong-boundary";
  $("#export-json").href = runURL() + "/export";
  $("#export-csv").hidden = run.phase === 4;
  $("#export-zip").hidden = run.phase === 4;
  $("#export-csv").href = runURL() + "/export?format=csv";
  $("#export-zip").href = runURL() + "/export?format=zip";
}
async function refreshRun(force = false) {
  if (!state.run) return;
  const id = state.run.id;
  const run = await api("/api/runs/" + id);
  if (state.run?.id !== id) return;
  const changed = run.revision !== state.run.revision || force;
  state.run = run;
  renderRun();
  if (changed) {
    state.queues = await api(runURL() + "/review-queue");
    renderTable();
    if ([2,3,4].includes(run.phase)) await renderCandidates(run);
    const records = await api(runURL() + "/events?after=" + state.events);
    for (const event of records) {
      $("#events").appendChild(node("li",new Date(event.timestamp*1000).toLocaleTimeString("zh-CN") + " · " +
        event.kind + (event.data.action ? " · " + (tools[event.data.action] || event.data.action) : "") +
        (event.data.status ? " · " + event.data.status : "")));
      state.events = event.id;
    }
    if (state.caseId && !state.roi && location.hash === "#evidence") await renderCase();
  }
}
async function renderCase() {
  const runId = state.run.id;
  const caseId = state.caseId;
  const path = runURL() + "/cases/" + caseId;
  const c = await api(path);
  if (state.run?.id !== runId || state.caseId !== caseId) return;
  const holder = $("#case-view");
  holder.replaceChildren(node("h3","病例 " + c.id));
  holder.append(node("p","基础分数 " + score(c.p) + "　｜　复核风险 " + score(c.risk)));
  if (c.policy_receipt) {
    const r = c.policy_receipt;
    holder.append(node("p","策略来源 " + (r.model || "本地策略") + " · " +
      (r.status === "ok" ? "真实返回" : "回退或阻塞") + (r.code ? " · " + r.code : "")));
  }
  if (state.run.mode === "real" && c.p !== null) {
    const images = node("div",null,{class:"images"});
    const views = state.run.dataset === "ddi" ? [["original","本地原图"]] :
      [["original","原图"],["model","模型输入预览"]];
    for (const [key,title] of views) {
      const figure = node("figure",null);
      const wrap = node("div",null,{class:"image-wrap"});
      const img = node("img",null,{src:path + "/image/" + key,alt:title});
      wrap.append(img);
      if (key === "original" && state.run.dataset !== "ddi" && state.run.status === "paused" && !state.run.superseded) {
        const canvas = node("canvas",null,{"aria-label":"在原图绘制 ROI"});
        wrap.append(canvas);
        const draw = () => {
          const r = canvas.getBoundingClientRect();
          if (!r.width || !r.height) return;
          canvas.width = r.width; canvas.height = r.height;
          const roi = state.roi || c.roi;
          if (!roi) return;
          const ctx = canvas.getContext("2d");
          ctx.strokeStyle = "#70ebc0"; ctx.lineWidth = 2;
          ctx.strokeRect(roi[0]*r.width,roi[1]*r.height,(roi[2]-roi[0])*r.width,(roi[3]-roi[1])*r.height);
        };
        let start;
        const point = e => {
          const r = canvas.getBoundingClientRect();
          return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),
            Math.max(0,Math.min(1,(e.clientY-r.top)/r.height))];
        };
        canvas.onpointerdown = e => {start = point(e); canvas.setPointerCapture(e.pointerId);};
        canvas.onpointermove = e => {
          if (!start) return;
          const p = point(e);
          state.roi = [Math.min(p[0],start[0]),Math.min(p[1],start[1]),Math.max(p[0],start[0]),Math.max(p[1],start[1])];
          draw();
        };
        canvas.onpointerup = () => {
          start = null;
          $("#roi-feedback").textContent = state.roi ? "已绘制。新范围仅用于人工分支，依赖结果需要重算。" : "请拖动绘制。";
        };
        img.onload = draw;
      }
      figure.append(wrap,node("figcaption",title));
      images.append(figure);
    }
    holder.append(images);
  }
  $("#exclude").replaceChildren(node("option","保留全部",{value:""}));
  for (const [key, result] of Object.entries(c.observations)) {
    if (!c.excluded.includes(key)) $("#exclude").append(node("option",tools[key] || key,{value:key}));
    const disclosure = node("details",null);
    disclosure.append(node("summary",(tools[key] || key) + " · " +
      (c.excluded.includes(key) ? "已排除" : result.status)), node("pre",JSON.stringify(result,null,2)));
    holder.append(disclosure);
  }
  if (!Object.keys(c.observations).length) holder.append(node("p","尚未获取验证证据。",{class:"muted"}));
  const evidence = node("div",null);
  const retrieval = node("button","查找质量依据",{class:"secondary"});
  retrieval.addEventListener("click",handle(async () => {
    const result = await api(path + "/evidence",{theme:"quality"});
    state.evidence.set(path,result);
    if (state.run?.id === runId && state.caseId === caseId) await renderCase();
  }));
  const saved = state.evidence.get(path);
  if (saved) {
    if (!saved.cards.length) evidence.textContent = "无可用来源支持。";
    for (const card of saved.cards) {
      const origin = node("a",card.title,{href:card.canonical_url,target:"_blank",rel:"noopener noreferrer"});
      evidence.append(node("p",card.short_summary),origin);
    }
  }
  if (state.run.phase === 3) renderMedical(holder, c);
  if (state.run.phase === 4) renderPhase4Case(holder, c);
  else holder.append(retrieval,evidence);
  renderRun();
}
async function loadRuns() {
  const list = await api("/api/runs");
  $("#run-picker").replaceChildren(node("option","选择批次",{value:""}));
  for (const run of list.reverse()) $("#run-picker").append(node("option",
    run.mode.toUpperCase() + " · " + run.id.slice(0,9) + (run.human_modified ? " · 人工" : ""),{value:run.id}));
  if (state.run) $("#run-picker").value = state.run.id;
}
async function selectRun(run) {
  state.run = run; state.caseId = null; state.roi = null; state.events = 0;
  sessionStorage.setItem("skinguard-current-run",run.id);
  $("#events").replaceChildren();
  $("#case-view").textContent = "从复核队列打开病例。";
  await Promise.all([loadRuns(),refreshRun(true)]);
}
async function change(operation, details = {}) {
  if (!state.run) throw Error("请先选择批次。");
  const path = runURL();
  let data;
  const retries = operation === "pause" ? 3 : 1;
  for (let attempt = 0; attempt < retries; attempt++) {
    try {
      if (operation === "pause") state.run = await api(path);
      data = await api(path + "/" + operation,{expected_revision:state.run.revision,...details});
      break;
    } catch (error) {
      if (error.code !== "STALE_REVISION" || attempt === retries-1) throw error;
    }
  }
  if (operation === "branch") await selectRun(data); else await refreshRun(true);
  notice(operation === "evaluate" ? "已排入独立评估任务。" : "操作已保存。");
}
async function jobs() {
  const entries = await api("/api/jobs");
  const list = $("#jobs");
  list.replaceChildren();
  if (!entries.length) list.textContent = "暂无准备任务。";
  for (const entry of entries.reverse().slice(0,12)) {
    const line = node("div",null,{class:"job"});
    line.append(node("div",(taskNames[entry.task] || entry.task) + " · " +
      (labels[entry.status] || entry.status) + (entry.total ? " · " + entry.done + "/" + entry.total : "") +
      (entry.error_code ? " · " + entry.error_code : "")));
    if (entry.result) {
      const d = node("details",null);
      d.append(node("summary","查看产物摘要"), node("pre",JSON.stringify(entry.result,null,2)));
      line.append(d);
    }
    if (entry.task === "phase3_index" && ["queued","running"].includes(entry.status)) {
      const cancel = node("button","取消医学索引构建",{class:"secondary"});
      cancel.addEventListener("click",handle(async () => {
        await api("/api/jobs/" + entry.id + "/cancel",{});
        await jobs();
      }));
      line.append(cancel);
    }
    list.append(line);
  }
  const result = entries.find(e => e.options?.run_id === state.run?.id && e.result)?.result;
  $("#evaluation-result").textContent = result ? JSON.stringify(result,null,2) : "";
}
const phase2Policies = [
  ["C0","基础概率"],["C1","基础与质量"],["C2","DINO 优先"],["C3","两模型平均"],["C4","两分数 stacking"],
  ["C5","固定工具"],["C6","学习式动作"],["C7","仅稳定性"],["Random","随机分配"],
  ["High-risk","高风险优先"],["Boundary","边界优先"],["Fixed-first","固定分配"],
  ["Shortlist-fixed","确定性候选策略"],["LLM","校内真实策略"]
];
const legacyPolicies = [...$("#run-form").elements.policy.options].map(item => [item.value,item.textContent]);
let phase2Status = {};
const concepts = {asymmetry:"不对称", irregular_border:"不规则边界", color_variation:"颜色变化",
  scale:"鳞屑", crust:"结痂", ulcer:"溃疡", erythema:"红斑", pigmented:"色素表现"};
function renderPhase4Case(holder, c) {
  for (const observation of Object.values(c.observations)) {
    const plan = observation.phase4_plan;
    if (!plan) continue;
    const query = plan.hypothesis?.query_intent === "low_image_quality" ? "拍摄曝光与图像质量" : "临床照片可见形态";
    holder.append(node("h3", plan.hypothesis ? "自动疑点 · " + query : "人工分支动作"));
    holder.append(node("p", (tools[observation.action] || observation.action) + " · " + observation.status
      + " · 分数 " + score(observation.risk_before) + " → " + score(observation.risk_after)));
    if (observation.action === "run_monet") holder.append(node("p","原始相似度 · 医学概念待验证"));
    holder.append(node("p","本地一般知识 · " + plan.retrieval.status + " · 文献语义待双人审核"));
    for (const item of plan.retrieval.evidence) {
      const url = new URL(item.locator);
      if (url.protocol !== "https:" || url.hostname !== "www.ncbi.nlm.nih.gov") continue;
      holder.append(node("a",item.title + " · " + item.section,{href:url.href,target:"_blank",rel:"noopener noreferrer"}),
        node("p",item.excerpt));
    }
  }
}
function renderMedical(holder, c) {
  const result = c.medical_inspection;
  if (result) holder.append(node("p", "人工检查 · 队列排名 " + result.before_rank + " → " + result.after_rank
      + " · 本地实际检索 " + result.retrieval_attempts + " 次"));
  const record = c.observations.retrieve_medical_evidence;
  if (record && !c.excluded.includes("retrieve_medical_evidence")) {
    const section = node("div",null);
    section.append(node("h3", "医学参考文献"), node("p", record.status + " · " + (record.corpus_version || "")));
    for (const item of record.evidence || []) {
      const url = new URL(item.source_url);
      if (url.protocol !== "https:" || url.hostname !== "www.ncbi.nlm.nih.gov") continue;
      section.append(node("a",item.title,{href:url.href,target:"_blank",rel:"noopener noreferrer"}),
        node("p", (item.applicability || "") + " · " + (item.excerpt || "")));
    }
    holder.append(section);
  }
  const run = state.run;
  if (run.status !== "paused" || run.superseded || c.base !== 0
      || c.observations.predict_second_model || run.budget - run.spent < 2 || c.roi) return;
  const intent = node("select",null,{"aria-label":"医学查询主题"});
  for (const [id, title] of Object.entries(concepts)) intent.append(node("option",title,{value:id}));
  const button = node("button","新建本地证据检查分支",{class:"secondary"});
  button.addEventListener("click",handle(async () => {
    const child = await api(runURL() + "/medical-inspection",{
      case_id:c.id, concept_id:intent.value, expected_revision:run.revision
    });
    await selectRun(child);
    state.caseId = c.id;
    location.hash = "evidence";
    await renderCase();
  }));
  holder.append(node("p","检查将使用 2 个视觉预算单位。医学主题由你选择，概念和检索不会修改风险。"),
    intent,button);
}
function refreshChoices() {
  const form = $("#run-form");
  const real = form.elements.mode.value === "real";
  $("#phase-select").hidden = false;
  const phase2 = real && form.elements.phase.value === "2";
  const phase3 = form.elements.phase.value === "3";
  const phase4 = form.elements.phase.value === "4";
  $("#dataset-select").hidden = !phase2;
  const ddi = form.elements.dataset.value === "ddi";
  const select = form.elements.policy;
  const prev = select.value;
  const options = phase4 ? [["P4-local-engineering","本地自动开发 · 证据待审核"],
    ["P4-strong-boundary","冻结 R1 边界 · DINO 对照"]] : phase3 ? phase2Policies.filter(([id]) =>
      ["Boundary","High-risk","Fixed-first","Random"].includes(id)) : phase2 ? phase2Policies : legacyPolicies;
  select.replaceChildren(...options.filter(([id]) =>
    (real || id !== "LLM") && (!real || id !== "A") &&
    (!phase2 || ((!ddi || !["LLM","C7"].includes(id)) && (id !== "LLM" || phase2Status.pad_cloud_authorized)))
  ).map(([id,text]) => node("option",text,{value:id})));
  if ([...select.options].some(option => option.value === prev)) select.value = prev;
  else if (phase4) select.value = "P4-local-engineering";
  else if (phase2 || phase3) select.value = "Boundary";
  else if (!real) select.value = "B3";
  if (phase4) {
    form.elements.mode.value = "real";
    form.elements.ratio.value = ".2";
    form.elements.multiplier.value = ".5";
  }
  for (const name of ["mode","ratio","multiplier"]) form.elements[name].disabled = phase4;
}
for (const name of ["mode","phase","dataset"]) $("#run-form").elements[name].addEventListener("change",refreshChoices);
for (const name of ["ratio","multiplier"]) {
  $("#run-form").elements[name].addEventListener("input",event => {event.currentTarget.dataset.edited = "1";});
}
async function phase2Config() {
  phase2Status = await api("/api/phase2");
  const option = $("#run-form").querySelector('option[value="ddi"]');
  option.disabled = !phase2Status.ddi_ready;
  if (option.disabled) $("#run-form").elements.dataset.value = "pad";
  const list=$("#phase2-status");
  list.replaceChildren();
  for (const [key,text] of [
    ["PAD 产物",phase2Status.pad ? "已就绪" : "待准备"],
    ["DDI 本地审计",phase2Status.ddi_ready ? "已就绪" : phase2Status.ddi_authorized ? "已许可，待推理" : "待确认"],
    ["真实 PAD API",phase2Status.pad_cloud_authorized ? "已允许数值摘要" : "仅合成请求已验收"],
    ["校内连接状态",phase2Status.provider_status],
    ["第二阶段锁",phase2Status.lock_sha256 ? phase2Status.lock_sha256.slice(0,12) : "尚未冻结"]
  ]) list.append(node("dt",key),node("dd",text));
  refreshChoices();
}
async function renderCandidates(run) {
  const out = await api(runURL() + "/candidates");
  if (state.run?.id !== run.id) return;
  const holder = $("#phase2-candidates");
  holder.replaceChildren(node("h3","当前预算分配"),
    node("p",(out.phase === 2 ? "边界风险 " + score(out.boundary) + " · " : "") + "剩余 " + out.remaining + " 次 · 初始阴性 " + out.negative + " 例"));
  const n = Object.values(state.queues).reduce((a,entries) => a + entries.length,0);
  const extra = state.queues.reviews?.length || 0;
  const routed = extra + (state.queues.positive?.length || 0) + (state.queues.unscored?.length || 0);
  holder.append(node("p","附加队列 " + extra + "/" + out.negative + " 初始阴性 · " + extra + "/" + n + " 全批 · 总队列 " + routed + "/" + n));
  if (out.candidates.length) {
    const list = node("ol",null);
    for (const candidate of out.candidates) {
      list.append(node("li",candidate.case_id.slice(0,12) + " · 第 " + candidate.rank + " 名 · " + score(candidate.risk)
        + " · " + candidate.actions.map(id => (tools[id] || id) + (id === "stability_probe" ? " (3)" : " (1)")).join(" / ")));
    }
    holder.append(list);
  }
  if (out.phase === 4) {
    const costs = run.phase4_costs || {};
    holder.append(node("p","本地检索 " + (costs.rag_queries || 0) + " 次 · 实际前向 "
      + (costs.physical_forwards || 0) + " 次 · 远程调用 0 次" + (run.stop_reason ? " · 停止 " + run.stop_reason : "")));
  }
}
$("#run-form").addEventListener("submit",handle(async e => {
  const payload = Object.fromEntries(new FormData(e.currentTarget));
  payload.ratio = Number(payload.ratio); payload.multiplier = Number(payload.multiplier);
  payload.phase = Number(payload.phase);
  if (payload.phase === 4) Object.assign(payload,{mode:"real",ratio:.2,multiplier:.5});
  if (payload.mode === "demo" && payload.phase === 2) payload.phase = 1;
  if (payload.phase !== 2) payload.dataset = "pad";
  await selectRun(await api("/api/runs",payload));
  notice("批次已就绪。");
}));
$("#run-picker").addEventListener("change",handle(async e => {
  if (e.target.value) await selectRun(await api("/api/runs/" + e.target.value));
}));
document.querySelectorAll("[data-operation]").forEach(btn => {
  btn.disabled = true;
  btn.addEventListener("click",handle(() => change(btn.dataset.operation)));
});
document.querySelectorAll("[data-queue]").forEach(btn => btn.addEventListener("click",() => {
  state.tab = btn.dataset.queue; renderTable();
}));
$("#branch-form").addEventListener("submit",handle(async e => {
  const values = Object.fromEntries(new FormData(e.currentTarget));
  await change("branch",{...values,case_id:state.caseId,roi:state.roi});
  location.hash = "workspace";
}));
$("#check").addEventListener("click",handle(async () => {
  const result = await api("/api/config/check",{});
  notice("PAD 元数据：" + (result.pad ? "已找到" : "缺失") + "。模型：" +
    Object.values(result.models).map(item => item.head ? "已校准" : "待训练").join(" / "));
}));
for (const [task,title] of Object.entries(taskNames)) {
  if (["evaluate","phase3_inspect"].includes(task)) continue;
  const b = node("button",title,{class:"secondary"});
  b.addEventListener("click",handle(async () => {await api("/api/jobs",{task}); await jobs();}));
  $("#jobs-controls").append(b);
}
window.addEventListener("hashchange",route);
route();
handle(async () => {
  await phase2Config();
  await loadRuns();
  const lastId = sessionStorage.getItem("skinguard-current-run");
  if (lastId && [...$("#run-picker").options].some(option => option.value === lastId)) {
    await selectRun(await api("/api/runs/" + lastId));
  }
  const config = await api("/api/config");
  const keys = {dataset:"数据",auth:"访问方式",cloud:"校内 API",ddi:"DDI",data_root:"数据目录"};
  for (const key of Object.keys(keys)) $("#config").append(node("dt",keys[key]),node("dd",config[key]));
  for (const [field,value] of Object.entries(config.preferences)) {
    $("#settings-form").elements[field].value = value;
    const input = $("#run-form").elements[field];
    if (!input.dataset.edited) input.value = value;
  }
  $("#settings-form").hidden = false;
  $("#run-form button[type=submit]").disabled = false;
})();
$("#settings-form").addEventListener("submit",handle(async e => {
  const values = Object.fromEntries(new FormData(e.currentTarget));
  const payload = {ratio:Number(values.ratio),multiplier:Number(values.multiplier)};
  const saved = await api("/api/config",payload,"PUT");
  for (const [key,value] of Object.entries(saved)) $("#run-form").elements[key].value = value;
  notice("设置已保存。");
}));
$("#secret-form").addEventListener("submit",handle(async e => {
  const input = e.currentTarget.elements.api_key;
  try {await api("/api/secrets",{api_key:input.value}); notice("密钥已保存在本机。Phase 2 使用实验锁所选的配置。");}
  finally {input.value = "";}
}));
let resultLoaded = false;
let secondResultsLoaded = false;
async function secondResults() {
  if (secondResultsLoaded) return;
  const value = await api("/api/phase2/results");
  if (!value.pad && !value.ddi && !value.llm) return;
  secondResultsLoaded = true;
  const panel = $("#phase2-results");
  panel.hidden = false;
  panel.replaceChildren(node("h3","第二阶段 · 探索性结果"));
  if (value.pad) {
    const table = node("table",null);
    for (const [policy,r] of Object.entries(value.pad.low_budget)) {
      const row = node("tr",null);
      for (const val of [policy,r.captured_fn + "/" + r.initial_fn,r.spent + "/" + r.budget]) row.append(node("td",val));
      table.append(row);
    }
    panel.append(node("p","PAD 低预算主点 · 捕获 FN / 原始 FN · 已用 B / 上限"),table);
  }
  if (value.llm) panel.append(node("p","真实 H2 · " + value.llm.H2 + " · 合法真实响应 " + value.llm.counts.valid_actual_responses));
  if (value.ddi) {
    panel.append(node("p","DDI 本地外部探索 · 图像尺度"));
    const table = node("table",null);
    for (const [group,r] of Object.entries(value.ddi.groups || {})) {
      const row = node("tr",null);
      for (const val of [group,r.registered,r.malignant,r.initial_fn,r.captured_fn]) row.append(node("td",val));
      table.append(row);
    }
    panel.append(table);
  }
}
async function lockedResults() {
  if (resultLoaded) return;
  const result = await api("/api/experiment");
  if (!result.primary) return;
  resultLoaded = true;
  const panel = $("#locked-results");
  panel.hidden = false;
  panel.append(node("h3","Phase 1 · PAD 原内部测试"),
    node("p","H1 " + result.interpretation.H1 + "　｜　该阶段未运行 H2　｜　肤色分组仅描述性"));
  const table = node("table",null);
  const title = node("thead",null);
  const heading = node("tr",null);
  for (const field of ["策略","原始 FN","捕获 FN","剩余 FN","逻辑推理用量"]) heading.append(node("th",field));
  title.append(heading); table.append(title);
  for (const [policy,row] of Object.entries(result.primary)) {
    const tr = node("tr",null);
    for (const value of [policy,row.initial_fn,row.captured_fn,row.residual_fn,row.spent]) tr.append(node("td",value));
    table.append(tr);
  }
  const chart = node("img",null,{src:"/api/experiment/figure/budget_capture",alt:"预算与假阴性捕获率对照图",class:"result-figure"});
  panel.append(table,chart);
}
async function showPhase3() {
  const information = await api("/api/phase3");
  const prep = $("#phase3-readiness");
  prep.hidden = false;
  const corpus = information.medrag;
  const apiBudget = information.ledger;
  const now = Date.now() / 1000;
  prep.replaceChildren(node("h3","第三阶段准备状态"),
    node("p", corpus ? "StatPearls " + corpus.documents + " 章 · " + corpus.chunks + " 片段" : "医学索引待构建"),
    node("p", information.monet ? "MONET 权重已准备 · 概念待独立标注" : "MONET 权重待准备"),
    node("p", apiBudget.available ? "校内 API 总账本 " + apiBudget.used + " / " + apiBudget.cap : "校内 API 账本不可用"),
    node("p", apiBudget.hard_block || (apiBudget.active_until > now ? "正在接收流式响应" :
      apiBudget.next_allowed_at > now ? "限流冷却至 " + new Date(apiBudget.next_allowed_at * 1000).toLocaleTimeString() : "本地实验可运行")));
}
async function phase3Results() {
  const data = await api("/api/phase3/results");
  const panel = $("#phase3-results");
  panel.hidden = false;
  panel.replaceChildren(node("h3","第三阶段实验 · 探索性"));
  if (data.h2_stream) {
    const h2 = data.h2_stream;
    panel.append(node("p","H2-R " + h2.status + " · " + (h2.failure_code || "")
       + " · 实际尝试 " + h2.counts.requests_reserved_and_attempted
       + " · 合格响应 " + h2.counts.valid_actual_responses));
  }
  if (data.h3_local) {
    panel.append(node("p","H3 全局本地对照 · K=25 · B=62"));
    const table = node("table",null);
    for (const entry of data.h3_local.h3.global.filter(row => row.budget === 62 && row.policy !== "Random")) {
      const row = node("tr",null);
      row.append(node("td",entry.policy),node("td",entry.captured_fn + "/" + entry.initial_fn),
        node("td",entry.spent + "/" + entry.budget)); table.append(row);
    }
    panel.append(table);
  }
  if (data.h5_development) panel.append(node("p", "H5 " + data.h5_development.status
      + " · 开发环境链路 " + data.h5_development.local_cases + " 例"));
  panel.append(node("a","打开聚合 JSON",{href:"/api/phase3/results",download:"skinguard-phase3.json"}));
}
let polling = false;
const reviewForm = $("#phase4-review-form");
let reviewPhotoURL = null;
async function reviewRequest(tail, body) {
  const kind = reviewForm.elements.kind.value;
  const token = reviewForm.elements.key.value.trim();
  const headers = {"X-SkinGuard-Review":token};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch("/api/phase4/review/" + kind + "/" + tail,
    body === undefined ? {headers} : {method:"POST",headers,body:JSON.stringify(body)});
  if (!response.ok) {
    const message = await response.json();
    throw Error(message.message || message.error_code);
  }
  return response;
}
$("#review-template").addEventListener("click",handle(async () => {
  const response = await reviewRequest("template");
  const url = URL.createObjectURL(await response.blob());
  node("a",null,{href:url, download:reviewForm.elements.kind.value + "-review.csv"}).click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}));
$("#review-material").addEventListener("click",handle(async () => {
  const token = encodeURIComponent(reviewForm.elements.namedItem("item").value.trim());
  if (!token) throw Error("请输入空白表内的盲病例或问题编号");
  const target = $("#review-item");
  if (reviewPhotoURL) URL.revokeObjectURL(reviewPhotoURL);
  target.replaceChildren();
  if (reviewForm.elements.kind.value === "monet") {
    const photo = await reviewRequest("image/" + token);
    reviewPhotoURL = URL.createObjectURL(await photo.blob());
    target.append(node("img",null,{src:reviewPhotoURL,alt:"临床照片 · 盲标材料",class:"result-figure"}));
    target.append(node("p","概念判定使用 present、absent、uncertain 或 not_applicable。"));
    return;
  }
  const response = await reviewRequest("question/" + token);
  const record = (await response.json()).data;
  target.append(node("h3",record.question),node("p",record.modality + " · " + record.display_status));
  for (const source of record.evidence) {
    const url = new URL(source.source_url);
    if (url.protocol !== "https:" || url.hostname !== "www.ncbi.nlm.nih.gov") continue;
    target.append(node("a",source.title + " · " + source.section,{href:url.href,target:"_blank",rel:"noopener noreferrer"}),
      node("p",source.source_id + " · " + source.excerpt));
  }
  target.append(node("p","文献判断使用 yes、no、uncertain 或 not_applicable。dino_action 和 monet_action 分别标注该来源是否支持使用 DINO 独立视觉检查或 MONET 表征检查。"));
}));
reviewForm.addEventListener("submit",handle(async () => {
  const file = reviewForm.elements.upload.files[0];
  if (!file || file.size > 1024 * 1024) throw Error("请选择完整的 UTF-8 CSV 审核表");
  const response = await reviewRequest("submission",{csv:await file.text()});
  const receipt = (await response.json()).data;
  reviewForm.elements.upload.value = "";
  notice("本次独立审核已封存，共 " + receipt.count + " 条。");
}));
async function showPhase4() {
  const data = await api("/api/phase4");
  const panel = $("#phase4-readiness");
  panel.hidden = false;
  panel.replaceChildren(node("h3","第四阶段准备状态"),
    node("p","本地索引 " + (data.medrag_version || "未准备") + " · " + (data.monet ? "MONET 已准备" : "MONET 未准备")),
    node("p","开发集数值串流已授权 · 医学概念与文献适用性待双人审核"),
    node("p","收到独立审核表 · MONET " + data.review_submissions_present.monet
      + "/2 · MedRAG " + data.review_submissions_present.medrag + "/2"),
    node("p",data.ledger ? "校内 API 总账本 " + data.ledger.charged + " / " + data.ledger.cap
      + " · 账面余量 " + data.ledger.remaining : "校内 API 账本不可用"));
}
async function phase5Results() {
  const data = await api("/api/phase5/results");
  const panel = $("#phase5-results");
  panel.hidden = !data;
  if (!data) return;
  const signature = JSON.stringify(data);
  if (panel.dataset.signature === signature) return;
  panel.dataset.signature = signature;
  panel.replaceChildren(node("h3", "GPT 反馈实验 · PAD 开发集 67 例"),
    node("p", data.requests + " 次串流请求 · " + data.plans + " 份有效计划 · 13 个复核名额"),
    node("p", "检索提示来自本地文献与工具的技术匹配，医学适用性待审核。"));
  const names = {GPT_retrieval:"GPT + 检索提示", GPT_masked:"GPT · 遮蔽提示",
    rule_retrieval:"规则 + 检索提示", rule_masked:"规则 · 遮蔽提示", R1:"R1 边界", C2:"直接 DINO"};
  for (const [key, name] of Object.entries(names)) {
    const arm = data.arms[key];
    if (!arm) continue;
    const outcome = arm.status === "complete" ? "捕获 " + arm.captured_fn + "/" + arm.initial_fn : "中断";
    const title = name + " · " + outcome + " · " + arm.spent + " 次检查";
    if (!arm.rounds) {
      panel.append(node("p", title));
      continue;
    }
    const details = node("details", null);
    details.append(node("summary", title), node("p", "覆盖 " + arm.distinct_cases + " 例 · 选择带提示的检查 "
      + arm.selected_matches + "/" + arm.matched));
    const rounds = node("ol", null);
    for (const round of arm.rounds) rounds.append(node("li", "DINO " + round.D + " · MONET " + round.M
      + " · 带提示的选择 " + round.selected_matches + " · 队列替换 " + round.queue_replacements + " 例"));
    details.append(rounds);
    panel.append(details);
  }
}
async function phase4Results() {
  const data = await api("/api/phase4/results");
  const records = node("ul",null);
  const labels = {pool6: "六动作 · 边界候选", pool12: "六动作 · 去重优先"};
  for (const row of data.results) records.append(node("li", (labels[row.policy] || row.policy) + " · " + row.captured_fn
    + "/" + row.initial_fn + " · 额外前向 " + row.logical_forwards));
  const panel = $("#phase4-results");
  panel.hidden = false;
  panel.replaceChildren(node("h3","第四阶段组级开发比较"),records,
    node("p","独立数据、真实医学 RAG 对照和医学 LLM 对照待完成。"));
  if (data.streams.length) panel.append(node("h3","校内数值串流 · 67 例开发批次"));
  for (const run of data.streams) {
    const name = run.arm === "e1" ? "E1 边界候选" : "E1 去重优先";
    const result = run.status === "complete"
      ? "捕获 " + run.captured_fn + "/" + run.initial_fn : "中断，捕获率不可估计";
    panel.append(node("p", name + " · " + result + " · " + run.requests + " 次请求 · "
      + run.rate_limits + " 次限流 · " + run.decisions + " 个有效计划"));
  }
  if (data.first_window) {
    panel.append(node("h3", "去重候选首轮 · 同一批病例的工具分配"));
    for (const [arm, title] of [["E0", "确定性对照"], ["E1", "deepseek-pro"]]) {
      const row = data.first_window[arm];
      panel.append(node("p", title + " · " + row.logical_checks + " 次检查覆盖 "
        + row.distinct_cases + " 例 · 已查病例剩余可选动作 " + row.remaining_tools_on_selected_cases));
    }
  }
}
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const health = await api("/api/health");
    $("#worker").textContent = health.worker ? "后台 worker 在线" : "后台 worker 离线";
    await refreshRun();
    if (["#prepare","#evaluation"].includes(location.hash)) await jobs();
    if (location.hash === "#prepare") {
      await showPhase3();
      await showPhase4();
    }
    if (location.hash === "#evaluation") {
      await lockedResults();
      await secondResults();
      await phase3Results();
      await Promise.all([phase4Results(), phase5Results()]);
    }
  } catch (error) {notice(error.message,true);} finally {polling = false;}
}
poll();
setInterval(poll, 1100);
