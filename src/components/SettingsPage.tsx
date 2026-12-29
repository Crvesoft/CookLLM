import { memo } from "react";
import type { UpdateCheckResult } from "../tauri";
import type { AppConfig, AppUpdatePhase, LlamaEngine, LlamaLogPayload } from "../types";
import AboutCard from "./settings/AboutCard";
import DynamicLoadCard from "./settings/DynamicLoadCard";
import EngineCard from "./settings/EngineCard";
import HfTokenCard from "./settings/HfTokenCard";
import NetworkCard from "./settings/NetworkCard";
import PerformanceCard from "./settings/PerformanceCard";
import PreferencesCard from "./settings/PreferencesCard";
import ShortcutsCard from "./settings/ShortcutsCard";
import SidebarNavCard from "./settings/SidebarNavCard";

interface Props {
  visible: boolean;
  config: AppConfig;
  activeEngine?: LlamaEngine;
  engines?: LlamaEngine[];
  onSelectActiveEngine?: (engine: LlamaEngine) => void;
  appUpdate: UpdateCheckResult | null;
  updatePhase: AppUpdatePhase;
  updatePercent?: number;
  scheduledOnExit: boolean;
  checkingUpdate: boolean;
  onCheckUpdate: (openWhenAvailable?: boolean) => Promise<UpdateCheckResult>;
  onOpenUpdateDialog: () => void;
  onPersist: (config: AppConfig, message?: string) => Promise<void>;
  onLog: (line: string, stream?: LlamaLogPayload["stream"]) => void;
  onOpenEngineHub?: () => void;
  onExportBackup: () => Promise<void>;
  onImportBackup: () => Promise<void>;
}

const SettingsPage = memo(
  function SettingsPage({ visible, config, activeEngine, engines, onSelectActiveEngine, appUpdate, updatePhase, updatePercent, scheduledOnExit, checkingUpdate, onCheckUpdate, onOpenUpdateDialog, onPersist, onLog, onOpenEngineHub, onExportBackup, onImportBackup }: Props) {
    return (
      <div hidden={!visible}>
        <section className="settings-stack">
          <PreferencesCard config={config} onPersist={onPersist} onLog={onLog} onExportBackup={onExportBackup} onImportBackup={onImportBackup} />
          <EngineCard config={config} activeEngine={activeEngine} engines={engines} onSelectActiveEngine={onSelectActiveEngine} onPersist={onPersist} onLog={onLog} onOpenEngineHub={onOpenEngineHub} />
          <SidebarNavCard config={config} onPersist={onPersist} />
          <PerformanceCard config={config} onPersist={onPersist} />
          <ShortcutsCard config={config} onPersist={onPersist} />
          <NetworkCard config={config} onPersist={onPersist} />
          <DynamicLoadCard config={config} onPersist={onPersist} />
          <HfTokenCard config={config} onPersist={onPersist} />
          <AboutCard config={config} appUpdate={appUpdate} updatePhase={updatePhase} updatePercent={updatePercent} scheduledOnExit={scheduledOnExit} checkingUpdate={checkingUpdate} onCheckUpdate={onCheckUpdate} onOpenUpdateDialog={onOpenUpdateDialog} onPersist={onPersist} onLog={onLog} />
        </section>
      </div>
    );
  },
  // 页面处于隐藏态时跳过来自 App 高频状态（日志/性能轮询等）的无谓重渲染，切回可见时自动按最新 props 刷新
  (prev, next) => !prev.visible && !next.visible,
);

export default SettingsPage;
