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

def test_ena_ftp_requires_size_restart_offset_and_valid_data():
    from fetch_ena import valid
    first=b"213 20\r\n150 Opening BINARY mode data connection for foo (20 bytes).\r\n"
    later=first.replace(b"150 ",b"350 Restart position accepted (10).\r\n150 ")
    assert valid(first,b"abcd",0,3,20,ftp=True)
    assert valid(later,b"abcd",10,13,20,ftp=True)
    assert not valid(later,b"abcd",9,12,20,ftp=True)
    assert not valid(first,b"abcd",10,13,20,ftp=True)
    assert not valid(later,b"abcd",10,13,21,ftp=True)
    assert not valid(later,b"abc",10,13,20,ftp=True)
    assert not valid(first,b"<Error><Code>",0,12,20,ftp=True)
