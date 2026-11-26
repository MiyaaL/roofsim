/** Browser download helper (kept out of the store so tests can stub it). */
export type Downloader = (blob: Blob, filename: string) => void;

export const browserDownload: Downloader = (blob, filename) => {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
};

export function jsonBlob(doc: unknown): Blob {
  return new Blob([JSON.stringify(doc, null, 2) + '\n'], { type: 'application/json' });
}
