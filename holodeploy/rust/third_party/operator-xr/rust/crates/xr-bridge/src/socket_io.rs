//! Socket adapter for embedding in hosts whose SIGPIPE disposition is default.
//!
//! std/mio scalar TCP writes use MSG_NOSIGNAL on Linux, whereas the vectored
//! path can use writev and terminate a C/C++ host on a disconnected peer.
//! Framed currently writes one contiguous buffer, so use scalar writes without
//! changing the embedding process's signal handlers or worker signal masks.
use std::{
    io,
    pin::Pin,
    task::{Context, Poll},
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

pub(crate) struct SocketIo<T>(pub T);
impl<T: AsyncRead + Unpin> AsyncRead for SocketIo<T> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_read(cx, buf)
    }
}
impl<T: AsyncWrite + Unpin> AsyncWrite for SocketIo<T> {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.get_mut().0).poll_write(cx, buf)
    }
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_flush(cx)
    }
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.get_mut().0).poll_shutdown(cx)
    }
    // Keep AsyncWrite's default non-vectored implementation.
}

#[cfg(test)]
#[path = "../tests/unit/socket_io.rs"]
mod tests;
