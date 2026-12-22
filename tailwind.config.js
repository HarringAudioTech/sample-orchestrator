/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./src/templates/**/*.html",
    "./src/static/js/**/*.js"
  ],
  theme: {
    extend: {},
  },
  plugins: [require("daisyui")],
  daisyui: {
    themes: [{
      studio: {
        ...require("daisyui/src/theming/themes")["light"],
        "primary": "#1d5c50",
        "primary-content": "#ffffff",
        "secondary": "#475569",
        "secondary-content": "#ffffff",
        "accent": "#1d5c50",
        "accent-content": "#ffffff",
        "neutral": "#24332f",
        "base-100": "#ffffff",
        "base-200": "#f5f7f6",
        "base-300": "#d5dfdb",
        "base-content": "#202e29",
        "info": "#e1eef5",
        "info-content": "#1c4c66",
        "success": "#dfefe5",
        "success-content": "#205336",
        "warning": "#faf0d8",
        "warning-content": "#6b4d12",
        "error": "#f8e6e4",
        "error-content": "#8b2e28",
        "--rounded-box": "0.75rem",
        "--rounded-btn": "0.375rem",
        "--rounded-badge": "0.375rem",
        "--btn-text-case": "none",
        "--btn-focus-scale": "1",
        "--animation-btn": "0",
      },
    }],
    darkTheme: "studio",
  },
}
