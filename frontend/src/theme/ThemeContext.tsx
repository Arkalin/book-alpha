import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

export type ThemeMode = "light" | "dark";

export interface ChartPalette {
  text: string;
  muted: string;
  axisLine: string;
  splitLine: string;
  tooltipBg: string;
  tooltipBorder: string;
  primary: string;
  secondary: string;
  positive: string;
  negative: string;
  warning: string;
  purple: string;
  series: string[];
  trainArea: string;
  validArea: string;
  testArea: string;
}

interface ThemeContextValue {
  theme: ThemeMode;
  toggleTheme: () => void;
  palette: ChartPalette;
}

const STORAGE_KEY = "bookalpha-dashboard-theme";

const LIGHT_PALETTE: ChartPalette = {
  text: "#0f172a",
  muted: "#64748b",
  axisLine: "#cbd5e1",
  splitLine: "#e2e8f0",
  tooltipBg: "rgba(255, 255, 255, 0.96)",
  tooltipBorder: "#cbd5e1",
  primary: "#2563eb",
  secondary: "#0891b2",
  positive: "#059669",
  negative: "#dc2626",
  warning: "#d97706",
  purple: "#7c3aed",
  series: ["#2563eb", "#059669", "#d97706", "#7c3aed", "#0891b2", "#dc2626"],
  trainArea: "rgba(37, 99, 235, 0.06)",
  validArea: "rgba(5, 150, 105, 0.08)",
  testArea: "rgba(124, 58, 237, 0.09)",
};

const DARK_PALETTE: ChartPalette = {
  text: "#f1f5f9",
  muted: "#94a3b8",
  axisLine: "#334a73",
  splitLine: "#1e2e4a",
  tooltipBg: "rgba(17, 26, 46, 0.96)",
  tooltipBorder: "#334a73",
  primary: "#60a5fa",
  secondary: "#22d3ee",
  positive: "#34d399",
  negative: "#f87171",
  warning: "#fbbf24",
  purple: "#a78bfa",
  series: ["#60a5fa", "#34d399", "#fbbf24", "#a78bfa", "#22d3ee", "#f87171"],
  trainArea: "rgba(96, 165, 250, 0.09)",
  validArea: "rgba(52, 211, 153, 0.11)",
  testArea: "rgba(167, 139, 250, 0.12)",
};

const ThemeContext = createContext<ThemeContextValue | null>(null);

function resolveInitialTheme(): ThemeMode {
  if (typeof window === "undefined") {
    return "light";
  }
  const stored = window.localStorage.getItem(STORAGE_KEY);
  if (stored === "light" || stored === "dark") {
    return stored;
  }
  return "light";
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<ThemeMode>(resolveInitialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem(STORAGE_KEY, theme);
  }, [theme]);

  const value = useMemo<ThemeContextValue>(
    () => ({
      theme,
      toggleTheme: () => setTheme((prev) => (prev === "light" ? "dark" : "light")),
      palette: theme === "dark" ? DARK_PALETTE : LIGHT_PALETTE,
    }),
    [theme],
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used inside ThemeProvider");
  }
  return ctx;
}
