use super::*;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[test]
fn broken_peer_does_not_raise_sigpipe_in_foreign_hosts() {
    const CHILD: &str = "OPERATOR_SOCKET_SIGPIPE_REGRESSION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "socket_io::tests::broken_peer_does_not_raise_sigpipe_in_foreign_hosts",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child status {:?}; {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    // This is a separate test process: never change the parallel test runner's
    // signal disposition. Rust main ignores SIGPIPE; C/C++ hosts do not.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let peer = tokio::net::TcpStream::connect(listener.local_addr().unwrap())
                .await
                .unwrap();
            let (socket, _) = listener.accept().await.unwrap();
            drop(peer);
            let mut socket = SocketIo(socket);
            assert_eq!(socket.read(&mut [0; 1]).await.unwrap(), 0); // FIN observed
            assert!(!socket.is_write_vectored());
            let mut failed = false;
            for _ in 0..4 {
                match socket
                    .write_vectored(&[io::IoSlice::new(&[]), io::IoSlice::new(b"closed")])
                    .await
                {
                    Ok(_) => {}
                    Err(error) => {
                        assert!(matches!(
                            error.kind(),
                            io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset
                        ));
                        failed = true;
                        break;
                    }
                }
            }
            assert!(failed, "closed peer must produce an IO error");
            socket.flush().await.unwrap();
            let _ = socket.shutdown().await;
        });
    assert_eq!(
        unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) },
        libc::SIG_DFL
    );
}
