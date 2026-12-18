import { ChevronDown, Download, FolderOpen, Moon, SlidersHorizontal, Sun, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { useI18n } from "../../i18n";
import { getModelsDir, openConfigDir, pickModelsDir, revealInFolder } from "../../tauri";
import type { AppConfig, DiskUsage, LlamaLogPayload } from "../../types";
import { formatBytes } from "../../utils";

interface Props {
  config: AppConfig;
  onPersist: (config: AppConfig, message?: string) => Promise<void>;
  onLog: (line: string, stream?: LlamaLogPayload["stream"]) => void;
  onExportBackup: () => Promise<void>;
  onImportBackup: () => Promise<void>;
}

export default function PreferencesCard({ config, onPersist, onLog, onExportBackup, onImportBackup }: Props) {
  const { t } = useI18n();
  const [modelsDisk, setModelsDisk] = useState<DiskUsage | null>(null);
  const [openMenu, setOpenMenu] = useState<"backup" | "models" | null>(null);

  useEffect(() => {
    if (!openMenu) return;
    const close = () => setOpenMenu(null);
    window.addEventListener("click", close);
    return () => window.removeEventListener("click", close);
  }, [openMenu]);
  useEffect(() => { void getModelsDir().then(setModelsDisk).catch(() => undefined); }, [config.modelsDir]);

  const chooseModelsDir = async () => {
    try {
      const picked = await pickModelsDir();
      if (!picked) return;
      await onPersist({ ...config, modelsDir: picked }, t("toast.dirChanged"));
      const usage = await getModelsDir();
      setModelsDisk(usage);
    } catch (error) {
      onLog(error instanceof Error ? error.message : String(error), "stderr");
    }
  };

  const openModelsDir = async () => {
    try {
      const path = modelsDisk?.path || config.modelsDir || (await getModelsDir())?.path;
      if (path) await revealInFolder(path);
    } catch (error) {
      onLog(error instanceof Error ? error.message : String(error), "stderr");
    }
  };

  const trayOn = config.minimizeToTrayOnClose !== false;

  return (
    <div className="settings-card preferences-card">
      <div className="settings-card-header">
        <div className="settings-card-icon"><SlidersHorizontal size={16} /></div>
        <h3>{t("st.preferencesTitle")}</h3>
      </div>
      <div className="settings-list">
        <div className="settings-row">
          <span className="settings-row-label">{t("st.themeTitle")}</span>
          <span className="settings-row-desc">{t("st.themeDesc")}</span>
          <div className="settings-control">
            <div className={`mini-seg settings-mini-seg${config.theme !== "light" ? " on-right" : ""}`} role="group" aria-label={t("st.themeTitle")}>
              <span className="seg-switch-thumb" aria-hidden="true" />
              <button type="button" className={config.theme === "light" ? "active" : ""} aria-pressed={config.theme === "light"} aria-label={t("lightLabel")} title={t("lightLabel")} onClick={() => void onPersist({ ...config, theme: "light" }, t("toast.lightTheme"))}><Sun size={13} /></button>
              <button type="button" className={config.theme !== "light" ? "active" : ""} aria-pressed={config.theme !== "light"} aria-label={t("darkLabel")} title={t("darkLabel")} onClick={() => void onPersist({ ...config, theme: "dark" }, t("toast.darkTheme"))}><Moon size={13} /></button>
            </div>
          </div>
        </div>
        <div className="settings-row">
          <span className="settings-row-label">{t("st.langTitle")}</span>
          <span className="settings-row-desc">{t("st.langDesc")}</span>
          <div className="settings-control">
            <div className={`mini-seg settings-mini-seg${config.language === "en" ? " on-right" : ""}`} role="group" aria-label={t("st.langTitle")}>
              <span className="seg-switch-thumb" aria-hidden="true" />
              <button type="button" className={config.language === "en" ? "" : "active"} aria-pressed={config.language !== "en"} aria-label="简体中文" title="简体中文" onClick={() => void onPersist({ ...config, language: "zh" }, t("toast.languageSet", { label: "简体中文" }))}>中</button>
              <button type="button" className={config.language === "en" ? "active" : ""} aria-pressed={config.language === "en"} aria-label="English" title="English" onClick={() => void onPersist({ ...config, language: "en" }, t("toast.languageSet", { label: "English" }))}>EN</button>
            </div>
          </div>
        </div>
        <div className="settings-row">
          <span className="settings-row-label">{t("st.storageTitle")}</span>
          <span className="settings-row-desc">{t("st.storageDesc")}</span>
          <div className="settings-control">
            <div className="backup-menu" onClick={(event) => event.stopPropagation()}>
              <button className="secondary-button compact settings-action-btn" onClick={() => setOpenMenu((menu) => (menu === "backup" ? null : "backup"))}><FolderOpen size={14} />{t("st.manageBackup")}<ChevronDown size={13} /></button>
              {openMenu === "backup" && <div className="context-menu backup-menu-list">
                <button onClick={() => { setOpenMenu(null); void onExportBackup(); }}><Download size={14} />{t("st.exportBackup")}</button>
                <button onClick={() => { setOpenMenu(null); void onImportBackup(); }}><Upload size={14} />{t("st.importBackup")}</button>
                <button onClick={() => { setOpenMenu(null); void openConfigDir().catch(() => undefined); }}><FolderOpen size={14} />{t("st.openConfigDir")}</button>
              </div>}
            </div>
          </div>
        </div>
        <div className="settings-row">
          <span className="settings-row-label">{t("st.modelsDirTitle")}</span>
          <span className="settings-row-desc">{modelsDisk ? t("st.modelsDirDesc", { free: formatBytes(modelsDisk.freeBytes) }) : t("st.modelsDirDesc", { free: "--" })}</span>
          <div className="settings-control">
            <div className="backup-menu" onClick={(event) => event.stopPropagation()}>
              <button className="secondary-button compact settings-action-btn" onClick={() => setOpenMenu((menu) => (menu === "models" ? null : "models"))}><FolderOpen size={14} />{t("st.manageModelsDir")}<ChevronDown size={13} /></button>
              {openMenu === "models" && <div className="context-menu backup-menu-list">
                <button onClick={() => { setOpenMenu(null); void openModelsDir(); }}><FolderOpen size={14} />{t("st.openModelsDir")}</button>
                <button onClick={() => { setOpenMenu(null); void chooseModelsDir(); }}><FolderOpen size={14} />{t("st.changeDir")}</button>
              </div>}
            </div>
          </div>
        </div>
        <div className="settings-row">
          <span className="settings-row-label">{t("st.trayTitle")}</span>
          <span className="settings-row-desc">{t("st.trayDesc")}</span>
          <div className="settings-control">
            <button className={"switch" + (trayOn ? " on" : "")} onClick={() => void onPersist({ ...config, minimizeToTrayOnClose: !trayOn }, trayOn ? t("toast.trayOff") : t("toast.trayOn"))} role="switch" aria-checked={trayOn}>
              <span className="switch-knob" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
