class TestShared:
    def test_a1(self, shared_class, shared_module, tmp_path):
        pass

    def test_a2(self, shared_class):
        pass


def test_b(shared_module, own_func, shared_session):
    pass


def test_c(shared_module, shared_proc):
    pass


def test_d():
    pass
