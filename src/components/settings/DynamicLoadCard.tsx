import { Eye, EyeOff, KeyRound, Route } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useI18n } from "../../i18n";
import type { AppConfig } from "../../types";

interface Props {
  config: AppConfig;
  onPersist: (config: AppConfig, message?: string) => Promise<void>;
}

function collectReservedPorts(config: AppConfig): Set<number> {
  const used = new Set<number>();
  const add = (port?: number) => {
    if (!port || port < 1 || port > 65535) return;
    used.add(port);
    if (port < 65535) used.add(port + 1);
  };
  config.models.forEach((model) => model.profiles.forEach((profile) => add(profile.port)));
  config.profiles?.forEach((profile) => add(profile.port));
  return used;
}

function randomApiKey(): string {
  // 与预设一致：CSPRNG 生成 96-bit 密钥
  const bytes = new Uint8Array(12);
  crypto.getRandomValues(bytes);
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return `sk-cookllm-${hex}`;
}

export default function DynamicLoadCard({ config, onPersist }: Props) {
  const { t } = useI18n();
  const enabled = config.dynamicLoadEnabled === true;
  const port = config.dynamicLoadPort || 9930;
  const host = config.dynamicLoadHost === "0.0.0.0" ? "0.0.0.0" : "127.0.0.1";
  const listPresets = config.dynamicLoadListPresets !== false;
  const [portDraft, setPortDraft] = useState(String(port));
  const [keyDraft, setKeyDraft] = useState(config.dynamicLoadApiKey || "");
  const [showKey, setShowKey] = useState(false);
  const reserved = useMemo(() => collectReservedPorts(config), [config]);
  // 输入框失焦保存后紧接着点击其它控件时，必须基于最新配置合并，避免后一次保存覆盖前一次改动
  const configRef = useRef(config);

  useEffect(() => { configRef.current = config; }, [config]);
  useEffect(() => { setPortDraft(String(port)); }, [port]);
  useEffect(() => { setKeyDraft(config.dynamicLoadApiKey || ""); }, [config.dynamicLoadApiKey]);

  const portNumber = Number(portDraft);
  const portInvalid = !Number.isInteger(portNumber) || portNumber < 1 || portNumber > 65535;
  const portConflict = !portInvalid && reserved.has(portNumber);
  const portError = portInvalid || portConflict;
  const portHint = portInvalid
    ? t("st.dynamicLoadPortInvalid")
    : portConflict
      ? t("st.dynamicLoadPortConflict")
      : t("st.dynamicLoadPortHint");

  // 切换策略固定为「等待就绪」
  const persist = (patch: Partial<AppConfig>, message?: string) => {
    const next: AppConfig = { ...configRef.current, ...patch, dynamicLoadMode: "wait" };
    configRef.current = next;
    void onPersist(next, message);
  };
  const commitPort = () => {
    if (portInvalid || portConflict || portNumber === port) {
      setPortDraft(String(port));
      return;
    }
    persist({ dynamicLoadPort: portNumber });
  };
  const savedKey = (config.dynamicLoadApiKey || "").trim();
  const commitKey = () => {
    const current = configRef.current;
    const next = keyDraft.trim() || undefined;
    const prev = (current.dynamicLoadApiKey || "").trim() || undefined;
    if (next === prev) {
      if (keyDraft !== (current.dynamicLoadApiKey || "")) setKeyDraft(next || "");
      return;
    }
    const message = !next
      ? t("st.dynamicLoadKeyCleared")
      : current.dynamicLoadEnabled === true
        ? t("st.dynamicLoadKeySaved")
        : t("st.dynamicLoadKeySavedPending");
    persist({ dynamicLoadApiKey: next }, message);
  };
  const generateKey = () => {
    const next = randomApiKey();
    setKeyDraft(next);
    setShowKey(true);
    persist(
      { dynamicLoadApiKey: next },
      t(configRef.current.dynamicLoadEnabled === true ? "st.dynamicLoadKeyGenerated" : "st.dynamicLoadKeyGeneratedPending"),
    );
  };

  return (
    <div className="settings-card dynamic-load-card">
      <div className="settings-card-header dynamic-load-header">
        <div className="settings-card-icon dynamic-load-icon"><Route size={16} /></div>
        <div className="dynamic-load-heading">
          <h3>{t("st.dynamicLoadTitle")}</h3>
          <p className="dynamic-load-sub">{t("st.dynamicLoadDesc")}</p>
        </div>
        <div className="settings-card-header-actions">
          <button
            type="button"
            className={"switch" + (enabled ? " on" : "")}
            role="switch"
            aria-checked={enabled}
            aria-label={t("st.dynamicLoadEnable")}
            title={t("st.dynamicLoadEnableDesc")}
            onClick={() => persist({ dynamicLoadEnabled: !enabled })}
          >
            <span className="switch-knob" />
          </button>
        </div>
      </div>

      <div className="dynamic-load-body">
        <div className="dl-row">
          <span className="dl-row-label">{t("st.dynamicLoadHost")}</span>
          <div className="dl-seg" role="group" aria-label={t("st.dynamicLoadHost")}>
            <button
              type="button"
              className={host === "127.0.0.1" ? "on" : ""}
              aria-pressed={host === "127.0.0.1"}
              onClick={() => persist({ dynamicLoadHost: "127.0.0.1" })}
            >
              {t("st.dynamicLoadHostLocal")}
            </button>
            <button
              type="button"
              className={host === "0.0.0.0" ? "on" : ""}
              aria-pressed={host === "0.0.0.0"}
              onClick={() => persist({ dynamicLoadHost: "0.0.0.0" })}
            >
              {t("st.dynamicLoadHostLan")}
            </button>
          </div>
          <span className="dl-row-label dl-row-label-split" title={t("st.dynamicLoadListHint")}>
            {t("st.dynamicLoadList")}
          </span>
          <div
            className="dl-seg"
            role="group"
            aria-label={t("st.dynamicLoadList")}
            title={t("st.dynamicLoadListHint")}
          >
            <button
              type="button"
              className={!listPresets ? "on" : ""}
              aria-pressed={!listPresets}
              onClick={() => persist({ dynamicLoadListPresets: false })}
            >
              {t("st.dynamicLoadListDefault")}
            </button>
            <button
              type="button"
              className={listPresets ? "on" : ""}
              aria-pressed={listPresets}
              onClick={() => persist({ dynamicLoadListPresets: true })}
            >
              {t("st.dynamicLoadListPresets")}
            </button>
          </div>
        </div>

        <div className="dl-row">
          <span className="dl-row-label">{t("st.dynamicLoadPort")}</span>
          <div className={"dl-field dl-port-field" + (portError ? " invalid" : "")} title={portHint}>
            <input
              type="text"
              inputMode="numeric"
              maxLength={5}
              value={portDraft}
              placeholder="9930"
              onChange={(event) => setPortDraft(event.target.value.replace(/[^\d]/g, ""))}
              onBlur={commitPort}
              onKeyDown={(event) => { if (event.key === "Enter") commitPort(); }}
              aria-label={t("st.dynamicLoadPort")}
              title={portHint}
            />
          </div>
          <span className="dl-row-label dl-row-label-split">{t("st.dynamicLoadKeyLabel")}</span>
          <div className="dl-field dl-key-field">
            <input
              type={showKey ? "text" : "password"}
              value={keyDraft}
              placeholder={t("st.dynamicLoadKeyPlaceholder")}
              onChange={(event) => setKeyDraft(event.target.value)}
              onBlur={commitKey}
              onKeyDown={(event) => { if (event.key === "Enter") commitKey(); }}
              aria-label={t("st.dynamicLoadKey")}
            />
            <button
              type="button"
              className="dl-key-btn"
              onMouseDown={(event) => event.preventDefault()}
              onClick={generateKey}
              title={t("f.generateApiKey")}
              aria-label={t("f.generateApiKey")}
            >
              <KeyRound size={14} />
            </button>
            <button
              type="button"
              className="dl-key-btn"
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => setShowKey((value) => !value)}
              title={showKey ? t("hide") : t("show")}
              aria-label={showKey ? t("hide") : t("show")}
            >
              {showKey ? <EyeOff size={14} /> : <Eye size={14} />}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
