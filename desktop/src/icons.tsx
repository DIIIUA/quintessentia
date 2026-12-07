// Small stroke icons, drawn inline so the app works fully offline and looks identical on Windows and Linux.
const P = {
  width: 18,
  height: 18,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.8,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
};

export const IconSetup = () => (
  <svg {...P}><path d="M12 3l2.2 5.4L20 10.6l-5.8 2.2L12 18.2l-2.2-5.4L4 10.6l5.8-2.2z" /><path d="M19 16v4M17 18h4" /></svg>
);
export const IconChat = () => (
  <svg {...P}><path d="M4 5h16v11H9l-5 4z" /></svg>
);
export const IconModels = () => (
  <svg {...P}><path d="M12 3 3 8l9 5 9-5z" /><path d="m3 13 9 5 9-5" /></svg>
);
export const IconSettings = () => (
  <svg {...P}><path d="M4 7h10M18 7h2M4 17h4M12 17h8" /><circle cx="16" cy="7" r="2" /><circle cx="10" cy="17" r="2" /></svg>
);
export const IconWorkbench = () => (
  <svg {...P}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="m8 10 3 2.5L8 15M13 15h4" /></svg>
);
export const IconMonitor = () => (
  <svg {...P}><path d="M3 17l5-6 4 4 4-7 5 9" /><path d="M3 21h18" /></svg>
);
export const IconServer = () => (
  <svg {...P}><rect x="4" y="4" width="16" height="6" rx="1.5" /><rect x="4" y="14" width="16" height="6" rx="1.5" /><path d="M8 7h.01M8 17h.01" /></svg>
);
export const IconDoctor = () => (
  <svg {...P}><path d="M12 21s-7-4.5-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 11c0 5.5-7 10-7 10z" /><path d="M9 12h2l1-2 1 4 1-2h1" /></svg>
);
export const IconSend = () => (
  <svg {...P}><path d="M5 12h13M13 6l6 6-6 6" /></svg>
);
export const IconStop = () => (
  <svg {...P}><rect x="6" y="6" width="12" height="12" rx="2" /></svg>
);
export const IconDownload = () => (
  <svg {...P}><path d="M12 4v11M7 10l5 5 5-5M5 20h14" /></svg>
);
export const IconMic = () => (
  <svg {...P}><rect x="9" y="3" width="6" height="11" rx="3" /><path d="M5 11a7 7 0 0 0 14 0M12 18v3M9 21h6" /></svg>
);
export const IconVolumeOff = () => (
  <svg {...P}><path d="M11 5 6 9H3v6h3l5 4zM22 9l-6 6M16 9l6 6" /></svg>
);
export const IconCopy = ({ small }: { small?: boolean }) => (
  <svg {...P} width={small ? 14 : 16} height={small ? 14 : 16}>
    <rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
  </svg>
);
export const IconCheck = ({ small }: { small?: boolean }) => (
  <svg {...P} width={small ? 14 : 16} height={small ? 14 : 16}>
    <path d="M5 13l4 4L19 7" />
  </svg>
);
export const IconMenu = () => (
  <svg {...P}><path d="M4 7h16M4 12h16M4 17h16" /></svg>
);
export const IconLock = ({ small }: { small?: boolean }) => (
  <svg {...P} width={small ? 13 : 16} height={small ? 13 : 16}>
    <rect x="5" y="11" width="14" height="9" rx="2" /><path d="M8 11V8a4 4 0 0 1 8 0v3" />
  </svg>
);
export const IconFolder = ({ small }: { small?: boolean }) => (
  <svg {...P} width={small ? 14 : 16} height={small ? 14 : 16}>
    <path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
  </svg>
);
export const IconTrash = ({ small }: { small?: boolean }) => (
  <svg {...P} width={small ? 14 : 16} height={small ? 14 : 16}>
    <path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3" />
  </svg>
);

/** Paperclip; `small` for inline chips. Drawn, so it looks the same without emoji fonts (Linux). */
export const IconClip = ({ small }: { small?: boolean }) => (
  <svg {...P} width={small ? 13 : 18} height={small ? 13 : 18} style={small ? { verticalAlign: "-2px" } : undefined}>
    <path d="M20 11.5 12.2 19.3a5 5 0 0 1-7.1-7.1l8.5-8.5a3.3 3.3 0 0 1 4.7 4.7l-8.5 8.5a1.7 1.7 0 0 1-2.4-2.4L15 6.9" />
  </svg>
);
