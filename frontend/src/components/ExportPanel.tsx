import React, { useEffect, useId, useRef, useState } from "react";
import { Check, Download, Loader2, Package, RefreshCw, RotateCcw } from "lucide-react";
import { studioApi } from "../api";
import { formatAssetTitle } from "../utils/assetTitle";
import { DisclosureSection } from "./ui/DisclosureSection";
import { EmptyState } from "./ui/EmptyState";
import { StudioToggle } from "./ui/StudioToggle";
import type { BoundaryMode, DerivativeInfo, ExportPresetOption, ExportSettings, JobRecord, SimplificationBackend, SimplificationStatus } from "../types";

interface Props {
  job: JobRecord | null;
  activeVariant: string;
  exportPresets: ExportPresetOption[];
  simplificationBackends?: SimplificationBackend[];
  defaultBackend?: SimplificationBackend;
  defaultTargetError?: number;
  onSelectVariant: (variant: string) => void;
  onOpenLibrary: () => void;
  onRefresh: () => Promise<void>;
}

function formatSize(bytes?: number): string {
  if (bytes === undefined) return "Unavailable";
  if (bytes < 1_000) return `${bytes} B`;
  if (bytes < 1_000_000) return `${(bytes / 1_000).toFixed(1)} kB`;
  return `${(bytes / 1_000_000).toFixed(1)}\u00A0MB`;
}

function formatTexture(width?: number, height?: number): string {
  if (width === undefined) return "Unavailable";
  if (width === 0) return "None";
  const formattedWidth = width.toLocaleString();
  return height ? `${formattedWidth} × ${height.toLocaleString()} px` : `${formattedWidth} px`;
}

const statusLabels: Record<SimplificationStatus, string> = {
  simplified: "Simplified",
  limited: "Simplified above target",
  already_at_target: "Already within target",
  unchanged: "No face reduction",
  fallback: "Fallback to original",
};

const engineLabels = { meshoptimizer: "Meshoptimizer", pyfqmr: "PyFQMR" };
const reasonLabels: Record<string, string> = {
  boundary_guard_triggered: "Boundary guard triggered",
  topology_guard_triggered: "Topology guard triggered",
  stepped_up_face_budget: "Increased face budget",
  boundary_lock_relaxed: "Boundary lock relaxed",
  face_budget_not_met: "Face budget not met",
};

function sameSettings(a: ExportSettings, b: ExportSettings | undefined): boolean {
  return a.backend === b?.backend
    && a.target_error === b.target_error
    && a.boundary_mode === b.boundary_mode
    && a.apply_transform === b.apply_transform
    && a.apply_lookdev === b.apply_lookdev
    && a.preserve_uv_seams === b.preserve_uv_seams;
}

function getPresetStatus(result: DerivativeInfo, masterFaces?: number): SimplificationStatus {
  if (result.simplification_status) return result.simplification_status;
  if (result.decimation_limitation?.startsWith("Kept the original geometry")) return "fallback";
  if (result.face_count === masterFaces) return result.target_met ? "already_at_target" : "unchanged";
  return result.target_met === false ? "limited" : "simplified";
}

export const ExportPanel: React.FC<Props> = ({
  job,
  activeVariant,
  exportPresets,
  simplificationBackends = ["meshoptimizer", "pyfqmr"],
  defaultBackend = "meshoptimizer",
  defaultTargetError = 0.01,
  onSelectVariant,
  onOpenLibrary,
  onRefresh,
}) => {
  const [exportingKey, setExportingKey] = useState<string | null>(null);
  const [buildError, setBuildError] = useState<{ key: string; message: string } | null>(null);
  const selectedJobId = useRef(job?.id);
  useEffect(() => { selectedJobId.current = job?.id; }, [job?.id]);
  const fieldId = useId();
  const [appliedSettings, setAppliedSettings] = useState<ExportSettings | null>(null);
  const [edits, setEdits] = useState<Partial<ExportSettings>>({});
  const applied: ExportSettings = appliedSettings ?? {
    backend: defaultBackend,
    target_error: defaultBackend === "meshoptimizer" ? defaultTargetError : null,
    boundary_mode: "adaptive",
    apply_transform: true,
    apply_lookdev: false,
    preserve_uv_seams: true,
  };
  const draft = { ...applied, ...edits };
  draft.target_error = draft.backend === "meshoptimizer" ? draft.target_error ?? defaultTargetError : null;
  const dirty = !sameSettings(applied, draft);
  const updateDraft = (change: Partial<ExportSettings>) => setEdits((current) => ({ ...current, ...change }));

  const canExport = Boolean(job && job.status === "COMPLETED" && job.master_glb_path);

  if (!job || !canExport) {
    return (
      <EmptyState
        icon={<Package size={24} />}
        title="No completed 3D asset selected"
        description={
          job
            ? `${formatAssetTitle(job)} is ${job.stage.toLowerCase()}. Export unlocks once generation completes.`
            : "Select a completed 3D asset from the Library to export GLB files."
        }
        actionLabel="Browse Library"
        onAction={onOpenLibrary}
      />
    );
  }

  const buildGlbHref = (jobId: string, variant: string) =>
    `/api/jobs/${jobId}/glb?variant=${encodeURIComponent(variant)}&download=true&apply_transform=${
      applied.apply_transform ? "true" : "false"
    }&apply_lookdev=${applied.apply_lookdev ? "true" : "false"}`;

  const handleCreatePreset = async (jobId: string, presetKey: string) => {
    const key = `${jobId}:${presetKey}`;
    setExportingKey(key);
    setBuildError(null);
    try {
      await studioApi.exportPreset(jobId, presetKey, {
        ...applied,
        source_sha256: job.metrics.glb_report?.sha256,
      });
      await onRefresh();
      if (selectedJobId.current === jobId) onSelectVariant(presetKey);
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      setBuildError({ key, message });
    } finally {
      setExportingKey(null);
    }
  };

  const masterReport = job.metrics.glb_report;
  const masterFaces = masterReport?.face_count ?? job.quality_report?.final_glb_faces;

  return (
    <div className="export-dialog-stack">
      <div className="export-options-grid">
        <section className="export-card" aria-label="Bake options">
          <h3 className="export-card-heading">Bake options</h3>
          <StudioToggle
            label="Bake orientation and scale"
            checked={draft.apply_transform}
            onChange={(apply_transform) => updateDraft({ apply_transform })}
          />
          <StudioToggle
            label="Bake LookDev adjustments"
            checked={draft.apply_lookdev}
            onChange={(apply_lookdev) => updateDraft({ apply_lookdev })}
          />
        </section>

        <section className="export-card export-settings-card" aria-label="Simplification settings">
          <DisclosureSection
            title="Simplification settings"
            summary={applied.backend === "meshoptimizer" ? `Meshoptimizer (error ${applied.target_error})` : "PyFQMR"}
          >
            <div className="field-row">
              <label htmlFor={`${fieldId}-backend`} className="field-label">
                Simplifier engine
              </label>
              <select
                id={`${fieldId}-backend`}
                className="select-sm"
                value={draft.backend}
                onChange={(e) => updateDraft({ backend: e.target.value as SimplificationBackend })}
              >
                {simplificationBackends.map((b) => (
                  <option key={b} value={b}>
                    {b === "meshoptimizer" ? "Meshoptimizer (attribute-aware)" : "PyFQMR (quadric)"}
                  </option>
                ))}
              </select>
            </div>
            {draft.backend === "meshoptimizer" && (
              <div className="field-row">
                <label htmlFor={`${fieldId}-error`} className="field-label">
                  Error tolerance
                </label>
                <select
                  id={`${fieldId}-error`}
                  className="select-sm"
                  value={String(draft.target_error)}
                  onChange={(e) => updateDraft({ target_error: Number(e.target.value) })}
                >
                  {draft.target_error !== null && ![0.005, 0.01, 0.02, 0.05].includes(draft.target_error) && (
                    <option value={draft.target_error}>{draft.target_error}</option>
                  )}
                  <option value="0.005">0.005 (High fidelity)</option>
                  <option value="0.01">0.01 (Balanced)</option>
                  <option value="0.02">0.02 (Aggressive)</option>
                  <option value="0.05">0.05 (Strong decimation)</option>
                </select>
              </div>
            )}
            <div className="field-row">
              <label htmlFor={`${fieldId}-boundary`} className="field-label">Boundary lock</label>
              <select
                id={`${fieldId}-boundary`}
                className="select-sm"
                value={draft.boundary_mode}
                onChange={(e) => updateDraft({ boundary_mode: e.target.value as BoundaryMode })}
              >
                <option value="adaptive">Adaptive</option>
                <option value="locked">Locked</option>
                <option value="unlocked">Unlocked</option>
              </select>
            </div>
          </DisclosureSection>
          <div className="export-actions">
            <button
              type="button"
              className={`btn btn-sm ${dirty ? "btn-primary" : "btn-secondary"}`}
              disabled={!dirty || exportingKey !== null}
              onClick={() => {
                setAppliedSettings(draft);
                setEdits({});
                setBuildError(null);
                if (exportPresets.some((preset) => preset.key === activeVariant)
                  && !sameSettings(draft, job.derivatives?.[activeVariant]?.export_settings)) {
                  onSelectVariant("master");
                }
              }}
            >
              Apply
            </button>
            <span role="status" className={`meta-xs ${dirty ? "text-warn" : "muted-text"}`}>
              {dirty ? "Unapplied changes" : "Settings applied"}
            </span>
          </div>
        </section>
      </div>

      <section className="export-card" aria-labelledby="export-master-heading">
        <div className="export-item-row">
          <div className="export-item-meta">
            <h3 id="export-master-heading" className="export-card-heading">Master GLB</h3>
            <dl className="export-metrics">
              <div><dt>Faces</dt><dd>{masterFaces?.toLocaleString() ?? "Unavailable"}</dd></div>
              <div><dt>Texture</dt><dd>{formatTexture(masterReport?.max_texture_width, masterReport?.max_texture_height)}</dd></div>
              <div><dt>File size</dt><dd>{formatSize(masterReport?.file_size_bytes)}</dd></div>
            </dl>
          </div>
          <div className="export-actions">
            <button
              type="button"
              className="btn btn-ghost btn-sm"
              aria-pressed={activeVariant === "master"}
              onClick={() => onSelectVariant("master")}
            >
              {activeVariant === "master" ? <Check size={14} aria-hidden="true" /> : <RotateCcw size={13} aria-hidden="true" />}
              View
            </button>
            <a
              className="btn btn-primary btn-sm"
              href={buildGlbHref(job.id, "master")}
              download
            >
              <Download size={14} aria-hidden="true" />
              <span>Download</span>
            </a>
          </div>
        </div>
      </section>

      {(job.derivatives?.refined_materials || job.derivatives?.refined_hard_surface) && (
        <section className="export-card">
          <h3 className="export-card-heading">Refined variants</h3>
          <div className="export-list">
            {(["refined_materials", "refined_hard_surface"] as const).map((dKey) => {
              const deriv = job.derivatives?.[dKey];
              if (!deriv) return null;
              return (
                <div key={dKey} className="export-item-row">
                  <div className="export-item-meta">
                    <span className="export-item-title">{deriv.label}</span>
                    <span className="meta-xs muted-text">
                      {deriv.face_count.toLocaleString()} faces, {formatSize(deriv.size_bytes)}
                    </span>
                  </div>
                  <div className="export-actions">
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      aria-pressed={activeVariant === dKey}
                      onClick={() => onSelectVariant(dKey)}
                    >
                      View
                    </button>
                    <a
                      className="btn btn-secondary btn-sm"
                      href={buildGlbHref(job.id, dKey)}
                      download
                    >
                      Download
                    </a>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      <section className="export-card" aria-labelledby="export-presets-heading">
        <div className="export-card-header">
          <h3 id="export-presets-heading" className="export-card-heading">Optimized presets</h3>
        </div>
        <div className="export-list">
          {exportPresets.map((preset) => {
            const saved = job.derivatives?.[preset.key];
            const existing = saved?.cache_key && sameSettings(applied, saved.export_settings)
              && (!masterReport?.sha256 || masterReport.sha256 === saved.source_sha256) ? saved : undefined;
            const key = `${job.id}:${preset.key}`;
            const busy = exportingKey === key;
            const error = buildError?.key === key ? buildError.message : null;
            const status = existing ? getPresetStatus(existing, masterFaces) : null;
            const title = preset.label.split(" (")[0];
            return (
              <article key={preset.key} className="export-item-row">
                <div className="export-item-meta">
                  <div className="export-item-heading">
                    <h4 className="export-item-title">{title}</h4>
                    <span role="status" className="export-item-status">
                      {busy ? (
                        <span className="export-badge">
                          <Loader2 size={12} className="spin" aria-hidden="true" /> Building
                        </span>
                      ) : error ? (
                        <span className="export-badge is-error">Build failed</span>
                      ) : status ? (
                        <span className={`export-badge is-${status}`}>{statusLabels[status]}</span>
                      ) : (
                        <span className="export-badge">{saved ? "Build with applied settings" : "Not built"}</span>
                      )}
                    </span>
                  </div>
                  <dl className="export-metrics">
                    <div><dt>Target faces</dt><dd>{preset.target_faces.toLocaleString()}</dd></div>
                    <div><dt>Actual faces</dt><dd>{existing?.face_count.toLocaleString() ?? "–"}</dd></div>
                    <div>
                      <dt>{existing ? "Texture" : "Texture cap"}</dt>
                      <dd>{existing ? formatTexture(existing.max_texture_width, existing.max_texture_height) : formatTexture(preset.max_texture_size)}</dd>
                    </div>
                    <div><dt>File size</dt><dd>{existing ? formatSize(existing.size_bytes) : "–"}</dd></div>
                  </dl>
                  {existing && (
                    <p className="export-item-detail">
                      {existing.applied_backend
                        ? engineLabels[existing.applied_backend]
                          + (existing.applied_target_error != null ? ` · Error tolerance ${existing.applied_target_error}` : "")
                          + (existing.applied_lock_border == null ? "" : existing.applied_lock_border ? " · Boundaries locked" : " · Boundaries unlocked")
                        : existing.simplification_status === "fallback" && existing.simplification_backend
                          ? `Original geometry · Tried ${engineLabels[existing.simplification_backend]}`
                            + (existing.target_error != null ? ` · Error tolerance ${existing.target_error}` : "")
                          : "Original geometry"}
                      {existing.reason_code && ` · ${reasonLabels[existing.reason_code] ?? existing.reason_code}`}
                      {existing.reason_code === "stepped_up_face_budget" && existing.applied_face_budget != null
                        && ` (${existing.applied_face_budget.toLocaleString()} faces)`}
                    </p>
                  )}
                  {!busy && (error || existing?.decimation_limitation) && (
                    <p className={`export-item-detail${error ? " text-err" : ""}`}>
                      {error || existing?.decimation_limitation}
                    </p>
                  )}
                </div>
                <div className="export-actions">
                  {existing ? (
                    <>
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm export-view"
                        aria-pressed={activeVariant === preset.key}
                        disabled={busy}
                        onClick={() => onSelectVariant(preset.key)}
                      >
                        {activeVariant === preset.key && <Check size={14} aria-hidden="true" />}
                        View
                      </button>
                      <button
                        type="button"
                        className="icon-btn-sm export-rebuild"
                        disabled={dirty || exportingKey !== null}
                        title="Build with applied settings"
                        aria-label={`Rebuild ${title}`}
                        onClick={() => void handleCreatePreset(job.id, preset.key)}
                      >
                        <RefreshCw size={14} aria-hidden="true" />
                      </button>
                      {busy ? (
                        <button type="button" className="btn btn-secondary btn-sm" disabled>Download</button>
                      ) : (
                        <a
                          className="btn btn-secondary btn-sm"
                          href={`/api/jobs/${job.id}/glb?variant=${encodeURIComponent(preset.key)}&preset_cache_key=${existing.cache_key}&download=true`}
                          download
                        >
                          Download
                        </a>
                      )}
                    </>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={dirty || exportingKey !== null}
                      aria-label={`Build ${title}`}
                      onClick={() => void handleCreatePreset(job.id, preset.key)}
                    >
                      {busy ? "Building…" : error ? "Retry" : "Build"}
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>
      </section>
    </div>
  );
};
