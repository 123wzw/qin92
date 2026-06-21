export default class WebSocketManager {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  public onMessage: ((msg: any) => void = () => {};
  public onOpen: () => void = () => {};
  public onClose: () => void = () => {};

  connect() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}/ws`;
    this.ws = new WebSocket(url);
    this.ws.onopen = () => this.onOpen();
    this.ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.type === 'pong') return;
        this.onMessage(data);
      } catch {}
    };
    this.ws.onclose = () => {
      this.onClose();
      this.reconnectTimer = window.setTimeout(() => this.connect(), 2000);
    };
  }

  send(data: any) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(data));
    }
  }

  close() {
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    this.ws?.close();
  }
}
