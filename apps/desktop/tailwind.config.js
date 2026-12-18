/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["'Plus Jakarta Sans'", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
      colors: {
        obsidian: {
          950: "#07080c",
          900: "#0d1017",
          800: "#141923",
          700: "#1e2533",
        },
        signal: {
          teal: "#2dd4bf",
          amber: "#f59e0b",
          emerald: "#10b981",
          crimson: "#ef4444",
          sky: "#38bdf8",
        },
      },
      boxShadow: {
        glass: "0 20px 50px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
        orb: "0 0 42px rgba(45, 212, 191, 0.22), inset 0 1px 1px rgba(255, 255, 255, 0.14)",
      },
    },
  },
  plugins: [],
};
