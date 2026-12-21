const byId = (id) => document.getElementById(id);
const percent = (value) => value == null ? "N/A" : `${(value * 100).toFixed(1)}%`;
const label = (value) => value.replaceAll("_", " ");
const modelNames = {};
const modelLabel = (engine) => modelNames[engine] || label(engine);

function cell(row, text, tag = "td") {
  const element = document.createElement(tag);
  element.textContent = text;
  row.append(element);
  return element;
}

async function loadResults() {
  try {
    const response = await fetch("results.json");
    if (response.status === 404) return;
    if (!response.ok) throw new Error("Report unavailable");
    const result = await response.json();
    for (const entry of result.leaderboard) modelNames[entry.engine] = entry.model === "small" ? "Whisper small (local)" : entry.model;
    byId("notice").textContent = result.demo
      ? "DEMO ONLY · Made-up text pairs. No audio was transcribed. These are not model findings."
      : result.partial
        ? "PARTIAL PILOT · Missing region coverage or transcriptions. Scores use only clips completed by every selected engine."
        : "MEASURED PILOT · Every selected engine was scored on the same clips. Read the limitations before comparing.";
    if (result.demo) byId("notice").classList.add("demo");
    if (result.demo) {
      byId("gap-label").textContent = "DEMO NUMBER — NOT A FINDING";
      byId("scores-heading").textContent = "Demo output only.";
    }
    byId("clip-count").textContent = result.compared_clips;
    byId("region-count").textContent = Object.values(result.region_counts).filter(n => n > 0).length;
    byId("engine-count").textContent = result.engines.length;
    byId("speaker-count").textContent = Object.values(result.speaker_counts).reduce((a, b) => a + b, 0);
    if (result.gaps.length) {
      const gap = [...result.gaps].sort((a, b) => b.gap_points - a.gap_points)[0];
      byId("gap").textContent = `${gap.gap_points.toFixed(1)} pp`;
      byId("gap-detail").textContent = `${modelLabel(gap.engine)}: ${percent(gap.best_wer)} in ${label(gap.best_region)} to ${percent(gap.worst_wer)} in ${label(gap.worst_region)}. Groups include different languages; this is not an accent-effect estimate.`;
    } else {
      byId("gap-detail").textContent = "At least two populated regions are needed to calculate a gap.";
    }
    const body = byId("leaderboard");
    body.replaceChildren();
    for (const entry of result.leaderboard) {
      const row = document.createElement("tr");
      cell(row, modelLabel(entry.engine));
      cell(row, entry.clips);
      cell(row, percent(entry.wer));
      body.append(row);
    }
    const table = byId("region-table");
    const head = document.createElement("thead");
    const header = document.createElement("tr");
    for (const title of ["District group", "Clips / speakers", ...result.engines.map(modelLabel)]) {
      cell(header, title, "th").scope = "col";
    }
    head.append(header);
    table.append(head);
    const regionBody = document.createElement("tbody");
    for (const [region, count] of Object.entries(result.region_counts)) {
      const row = document.createElement("tr");
      cell(row, label(region));
      cell(row, `${count} / ${result.speaker_counts[region]}`);
      for (const engine of result.engines) {
        const value = result.regions.find(r => r.region === region && r.engine === engine)?.wer;
        const entry = cell(row, percent(value));
        if (value != null) entry.style.backgroundColor = `hsl(${100 - Math.min(1, value) * 80} 45% 90%)`;
      }
      regionBody.append(row);
    }
    table.append(regionBody);
    byId("region-section").hidden = false;
    byId("heatmap").src = "heatmap.png";
  } catch {
    byId("notice").textContent = "Results could not be loaded. Serve this folder with a local web server, or check that results.json is valid.";
  }
}

loadResults();
