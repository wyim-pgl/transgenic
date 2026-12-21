def test_injected_error_is_rejected_despite_correct_length():
    from fetch_ena import valid
    data=b"0123"
    h=b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 10-13/15\r\n"
    assert valid(h,data,10,13,15)
    assert not valid(h,b"012",10,13,15)
    assert not valid(h,data,11,14,15)
    assert not valid(h.replace(b"206",b"200"),data,10,13,15)
    assert not valid(h,data,10,13,16)
    error=b"<Error><Code>ConnectionClosedException</Code></Error>"
    assert not valid(f"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-{len(error)-1}/100\r\n".encode(),
                     error,0,len(error)-1,100)
