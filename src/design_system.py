"""Shared visual tokens for the desktop workspace and portable HTML reports."""

COLORS = {
    "navy": "#14283f", "background": "#f3f6fb", "surface": "#ffffff",
    "ink": "#20354d", "muted": "#64748b", "border": "#dce5ef",
    "accent": "#00877d", "accent_soft": "#def5ef", "accent_bright": "#68dfc7",
    "nav_active": "#194957", "nav_muted": "#a9bacc", "danger": "#b44b53",
    "warning": "#b77a20", "info": "#347aab", "row_alt": "#f8fafc", "divider": "#b8c6d6",
}
SCORE_DIGITS = 3
TIME_DIGITS = 2
FONT = "Segoe UI"


def report_css():
    variables = ";".join(f"--bench-{key.replace('_', '-')}:{value}" for key, value in COLORS.items())
    return (":root{" + variables + ';--bench-font:"Segoe UI",Arial,sans-serif;--bench-radius:12px;'
            "--ink:var(--bench-ink);--muted:var(--bench-muted);--line:var(--bench-border);--accent:var(--bench-accent)}\n"
            'body,body.review-page{background:var(--bench-background);color:var(--bench-ink);font-family:var(--bench-font)}\n'
            '.review-site-header{background:var(--bench-navy)}\n'
            '.review-site-header b span{color:var(--bench-accent-bright)}\n'
            '.review-panel,.review-kpi,.review-technical{background:var(--bench-surface);border-color:var(--bench-border);border-radius:var(--bench-radius)}\n'
            '.review-shell .eyebrow,.review-panel label,.review-text h3{color:var(--bench-accent)}\n'
            '#review-models button[aria-pressed=true]{color:var(--bench-accent);border-bottom-color:var(--bench-accent)}\n'
            '.review-text,.review-empty{background:var(--bench-background)}\n')


def install_desktop_theme(root):
    import ttkbootstrap as bootstrap
    from ttkbootstrap.style import ThemeDefinition

    style = bootstrap.Style(theme="bootstrap-light")
    style.register_theme(ThemeDefinition("translation", colors={
        "primary": COLORS["accent"], "secondary": COLORS["muted"], "success": COLORS["accent"],
        "info": COLORS["info"], "warning": COLORS["warning"], "danger": COLORS["danger"],
        "light": COLORS["background"], "dark": COLORS["navy"], "bg": COLORS["background"],
        "fg": COLORS["ink"], "selectbg": COLORS["accent_soft"], "selectfg": COLORS["ink"],
        "border": COLORS["border"], "inputfg": COLORS["ink"], "inputbg": COLORS["surface"],
        "active": COLORS["accent_soft"],
    }, mode="light"))
    style.theme_use("translation")
    root.configure(background=COLORS["background"])
    style.configure(".", font=(FONT, 10))
    style.configure("Page.TFrame", background=COLORS["background"])
    style.configure("Card.TFrame", background=COLORS["surface"], borderwidth=1, relief="solid", bordercolor=COLORS["border"], lightcolor=COLORS["surface"], darkcolor=COLORS["border"])
    style.configure("CardBody.TFrame", background=COLORS["surface"])
    style.configure("Card.TLabel", background=COLORS["surface"], foreground=COLORS["ink"])
    style.configure("Muted.TLabel", foreground=COLORS["muted"])
    style.configure("CardMuted.TLabel", background=COLORS["surface"], foreground=COLORS["muted"])
    style.configure("Title.TLabel", font=(FONT, 23, "bold"), foreground=COLORS["ink"])
    style.configure("Section.TLabel", font=(FONT, 12, "bold"), foreground=COLORS["ink"])
    style.configure("CardTitle.TLabel", font=(FONT, 12, "bold"), background=COLORS["surface"])
    style.configure("Card.TCheckbutton", background=COLORS["surface"], foreground=COLORS["ink"])
    style.configure("Metric.TLabel", font=(FONT, 32, "bold"), background=COLORS["surface"], foreground=COLORS["ink"])
    style.configure("Run.TButton", background=COLORS["accent"], foreground="white", padding=(16, 10))
    style.map("Run.TButton", background=[("active", "#006f67"), ("disabled", "#9fb5b2")])
    style.layout("History.TRadiobutton", style.layout("TButton"))
    style.configure("History.TRadiobutton", padding=(14, 8), background=COLORS["surface"],
                    foreground=COLORS["ink"], bordercolor=COLORS["border"], borderwidth=1, relief="solid")
    style.map("History.TRadiobutton", background=[("selected", COLORS["accent"]), ("active", COLORS["accent_soft"])],
              foreground=[("selected", "white")], bordercolor=[("selected", COLORS["accent"])])
    style.configure("Treeview", rowheight=36, background=COLORS["surface"], fieldbackground=COLORS["surface"])
    style.configure("Treeview.Heading", font=(FONT, 10, "bold"), padding=(12, 10),
                    background=COLORS["row_alt"], relief="solid", borderwidth=1,
                    bordercolor=COLORS["divider"], lightcolor=COLORS["divider"], darkcolor=COLORS["divider"])
    style.map("Treeview.Heading", bordercolor=[("active", COLORS["divider"]), ("focus", COLORS["divider"])],
              background=[("active", COLORS["accent_soft"])])
    style.map("Treeview", background=[("selected", COLORS["accent_soft"])], foreground=[("selected", COLORS["ink"])])
    return style
