import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiProxyConfig = {
  target: process.env.VITE_PROXY_TARGET || "http://127.0.0.1:8000",
  changeOrigin: true,
  configure: (proxy: { on: (event: string, cb: (...args: unknown[]) => void) => void }) => {
    proxy.on("error", (_err: unknown, _req: unknown, res: unknown) => {
      const serverRes = res as {
        headersSent?: boolean;
        writeHead?: (status: number, headers: Record<string, string>) => void;
        end?: (body: string) => void;
      };
      if (serverRes && !serverRes.headersSent && serverRes.writeHead && serverRes.end) {
        serverRes.writeHead(503, { "Content-Type": "application/json" });
        serverRes.end(
          JSON.stringify({
            detail:
              "Backend API is unreachable on http://127.0.0.1:8000. Start FastAPI in backend/ before loading the dashboard.",
          })
        );
      }
    });
  },
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": apiProxyConfig,
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/api": apiProxyConfig,
    },
  },
});
